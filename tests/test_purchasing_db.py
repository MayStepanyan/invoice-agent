import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from invoice_agent.purchasing.database import PurchasingDB
from invoice_agent.purchasing.models import PurchaseOrder, Tolerance, Vendor


@pytest.fixture
def frozen(tmp_path: Path) -> Path:
    path = tmp_path / "frozen.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE vendors (vendor_id TEXT PRIMARY KEY, name TEXT, tax_id TEXT, address TEXT, currency TEXT);
            CREATE TABLE purchase_orders (
                po_number TEXT PRIMARY KEY, vendor_id TEXT, amount_cents INTEGER, currency TEXT, status TEXT,
                issued_on TEXT
            );
            INSERT INTO config VALUES ('tolerance_pct', '0.01'), ('tolerance_abs', '5.00');
            INSERT INTO vendors VALUES ('V2', 'Other Co', 'x', 'x', 'EUR'),
                                       ('V1', 'Johnston, LLC.', 'x', 'x', 'GBP');
            INSERT INTO purchase_orders VALUES
                ('PO-3', 'V1', 50000, 'GBP', 'paid', '2026-01-01'),
                ('PO-2', 'V1', 144050, 'GBP', 'open', '2026-01-01'),
                ('PO-1', 'V1', 144000, 'GBP', 'open', '2026-01-01'),
                ('PO-4', 'V2', 144000, 'EUR', 'open', '2026-01-01');
            """
        )
    return path


@pytest.fixture
def db(frozen: Path) -> PurchasingDB:
    return PurchasingDB(frozen)


def decisions(db: PurchasingDB) -> list[tuple[str, str]]:
    with sqlite3.connect(db.path) as conn:
        return conn.execute("SELECT doc_id, po_number FROM decisions ORDER BY doc_id").fetchall()


def test_missing_file_is_not_created(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PurchasingDB(tmp_path / "nope.sqlite")


def test_working_copy_leaves_the_frozen_file_alone(frozen: Path, tmp_path: Path) -> None:
    before = frozen.read_bytes()
    work = PurchasingDB.working_copy(frozen, tmp_path / "agent" / "work.sqlite")
    work.record_decision("d1", "approved", "PO-1", None, "agent")
    assert frozen.read_bytes() == before
    again = PurchasingDB.working_copy(frozen, work.path)  # existing copy kept, decisions and all
    assert decisions(again) == [("d1", "PO-1")]


def test_reads(db: PurchasingDB) -> None:
    assert db.tolerance() == Tolerance(pct=Decimal("0.01"), abs=Decimal("5.00"))
    assert [v.vendor_id for v in db.vendors()] == ["V1", "V2"]
    assert db.vendor("V2") == Vendor(vendor_id="V2", name="Other Co", currency="EUR")
    assert db.vendor("V9") is None
    assert db.vendor_by_name("johnston llc").vendor_id == "V1"  # type: ignore[union-attr]
    assert db.vendor_by_name("Johnston") is None
    assert db.purchase_order("PO-2") == PurchaseOrder(
        po_number="PO-2",
        vendor_id="V1",
        amount=Decimal("1440.50"),
        currency="GBP",
        status="open",
    )
    assert db.purchase_order("PO-9") is None


def test_approval_uses_up_the_po(db: PurchasingDB) -> None:
    assert [p.po_number for p in db.open_purchase_orders("V1")] == ["PO-1", "PO-2"]
    db.record_decision("d1", "rejected", "PO-2", None, "ann")
    db.record_decision("d2", "approved", "PO-1", None, "agent")
    assert [p.po_number for p in db.open_purchase_orders("V1")] == ["PO-2"]
    assert db.po_used_by("PO-1", "d3") == "d2"
    assert db.po_used_by("PO-1", "d2") is None  # its own approval
    assert db.po_used_by("PO-2", "d3") is None


def test_one_approval_per_po(db: PurchasingDB) -> None:
    assert db.record_decision("d1", "approved", "PO-1", None, "agent") is None
    assert db.record_decision("d2", "approved", "PO-1", None, "ann") == "d1"
    assert db.record_decision("d1", "approved", "PO-1", None, "ann") is None  # rerun of the holder
    assert decisions(db) == [("d1", "PO-1")]
    assert db.record_decision("d2", "rejected", "PO-1", None, "ann") is None  # only approvals use a PO up


def test_forget_invoice_frees_the_number(db: PurchasingDB) -> None:
    db.register_invoice("V1", "INV-1", "d1")
    db.forget_invoice("d1")
    assert db.register_invoice("V1", "INV-1", "d2") is None


def test_register_invoice_flags_duplicates(db: PurchasingDB) -> None:
    assert db.register_invoice("V1", "INV-1", "d1") is None
    assert db.register_invoice("V1", "INV-1", "d1") is None  # rerun
    assert db.register_invoice("V1", "INV-1", "d2") == "d1"
    assert db.register_invoice("V2", "INV-1", "d3") is None  # other vendor


def test_correction_frees_the_old_invoice_number(db: PurchasingDB) -> None:
    db.register_invoice("V1", "INV-1", "d1")
    assert db.register_invoice("V1", "INV-1", "d2") == "d1"
    db.register_invoice("V1", "INV-7", "d1")  # reviewer corrected d1's number
    assert db.register_invoice("V1", "INV-1", "d2") is None
    assert db.register_invoice("V1", "INV-7", "d3") == "d1"


def test_decisions_and_corrections(db: PurchasingDB) -> None:
    db.record_decision("d1", "rejected", None, "no_open_po", "ann")
    db.record_decision("d1", "approved", "PO-1", None, "agent")
    db.log_correction("d1", "po_number", None, "PO-1", "ann")
    with sqlite3.connect(db.path) as conn:
        assert conn.execute("SELECT * FROM decisions").fetchall() == [("d1", "approved", "PO-1", None, "agent")]
        assert conn.execute("SELECT doc_id, field, old_value, new_value, reviewer FROM corrections").fetchall() == [
            ("d1", "po_number", None, "PO-1", "ann")
        ]
