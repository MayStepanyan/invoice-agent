"""The buyer's purchasing data in SQLite: config, vendors and POs, plus the tables the agent writes.

One connection per call: graph nodes may run on worker threads, and a sqlite3 connection must stay
on the thread that opened it.
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path

from invoice_agent.domain.invoice import normalize_vendor
from invoice_agent.domain.money import CENT
from invoice_agent.purchasing.models import PurchaseOrder, Tolerance, Vendor

_AGENT_TABLES = """
CREATE TABLE IF NOT EXISTS seen_invoices (
    vendor_id TEXT NOT NULL,
    invoice_number TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    PRIMARY KEY (vendor_id, invoice_number)
);
CREATE TABLE IF NOT EXISTS decisions (
    doc_id TEXT PRIMARY KEY,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    po_number TEXT,
    reason TEXT,
    decided_by TEXT NOT NULL
);
-- Two invoices racing for one PO: the second approval fails here, not in a check before it.
CREATE UNIQUE INDEX IF NOT EXISTS one_approval_per_po ON decisions (po_number) WHERE decision = 'approved';
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY,
    doc_id TEXT NOT NULL,
    field TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""
_VENDOR_COLUMNS = "vendor_id, name, currency"
_PO_COLUMNS = "po_number, vendor_id, amount_cents, currency, status"


class PurchasingDB:
    """The purchasing database; opening it adds the agent's tables if they are missing."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with self._connect() as db:
            db.executescript(_AGENT_TABLES)

    @classmethod
    def working_copy(cls, frozen: Path, path: Path) -> PurchasingDB:
        """Open `path`, first copying `frozen` there if it does not exist; `frozen` stays as generated."""
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(frozen, path)
        return cls(path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    # Buyer's data: read only

    def tolerance(self) -> Tolerance:
        """The buyer's amount tolerance."""
        with self._connect() as db:
            config = dict(db.execute("SELECT key, value FROM config").fetchall())
        return Tolerance(pct=Decimal(config["tolerance_pct"]), abs=Decimal(config["tolerance_abs"]))

    def vendors(self) -> list[Vendor]:
        """Every vendor in the vendor table."""
        with self._connect() as db:
            rows = db.execute(f"SELECT {_VENDOR_COLUMNS} FROM vendors ORDER BY vendor_id").fetchall()
        return [Vendor(**dict(row)) for row in rows]

    def vendor(self, vendor_id: str) -> Vendor | None:
        """Vendor by id, or None."""
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_VENDOR_COLUMNS} FROM vendors WHERE vendor_id = ?",
                (vendor_id,),
            ).fetchone()
        return Vendor(**dict(row)) if row else None

    def vendor_by_name(self, name: str) -> Vendor | None:
        """Exact match on the normalized name; fuzzy matching is `VendorMatcher`'s job."""
        key = normalize_vendor(name)
        with self._connect() as db:
            rows = db.execute(f"SELECT {_VENDOR_COLUMNS} FROM vendors").fetchall()
        return next(
            (Vendor(**dict(r)) for r in rows if normalize_vendor(r["name"]) == key),
            None,
        )

    def purchase_order(self, po_number: str) -> PurchaseOrder | None:
        """PO by its canonical number, whatever its status, or None."""
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_PO_COLUMNS} FROM purchase_orders WHERE po_number = ?",
                (po_number,),
            ).fetchone()
        return _to_purchase_order(row) if row else None

    def open_purchase_orders(self, vendor_id: str) -> list[PurchaseOrder]:
        """The vendor's open POs that no approved invoice has used."""
        with self._connect() as db:
            rows = db.execute(
                f"""SELECT {_PO_COLUMNS} FROM purchase_orders
                   WHERE vendor_id = ? AND status = 'open'
                     AND po_number NOT IN (SELECT po_number FROM decisions
                                           WHERE decision = 'approved' AND po_number IS NOT NULL)
                   ORDER BY po_number""",
                (vendor_id,),
            ).fetchall()
        return [_to_purchase_order(row) for row in rows]

    def po_used_by(self, po_number: str, doc_id: str) -> str | None:
        """The other approved invoice that used up this PO, or None."""
        with self._connect() as db:
            row = db.execute(
                "SELECT doc_id FROM decisions WHERE decision = 'approved' AND po_number = ? AND doc_id != ?",
                (po_number, doc_id),
            ).fetchone()
        return row["doc_id"] if row else None

    # The agent's records

    def register_invoice(self, vendor_id: str, invoice_number: str, doc_id: str) -> str | None:
        """Record `doc_id` as this vendor's invoice `invoice_number`; returns the earlier doc if one was.

        Safe to rerun for the same doc, and after a correction drops the doc's old number.
        """
        with self._connect() as db:
            db.execute(
                "DELETE FROM seen_invoices WHERE doc_id = ? AND NOT (vendor_id = ? AND invoice_number = ?)",
                (doc_id, vendor_id, invoice_number),
            )
            db.execute(
                "INSERT OR IGNORE INTO seen_invoices VALUES (?, ?, ?)",
                (vendor_id, invoice_number, doc_id),
            )
            owner = db.execute(
                "SELECT doc_id FROM seen_invoices WHERE vendor_id = ? AND invoice_number = ?",
                (vendor_id, invoice_number),
            ).fetchone()["doc_id"]
        return owner if owner != doc_id else None

    def forget_invoice(self, doc_id: str) -> None:
        """Drop a rejected doc's invoice number, so the vendor can resend it corrected."""
        with self._connect() as db:
            db.execute("DELETE FROM seen_invoices WHERE doc_id = ?", (doc_id,))

    def record_decision(
        self,
        doc_id: str,
        decision: str,
        po_number: str | None,
        reason: str | None,
        decided_by: str,
    ) -> str | None:
        """Store the final decision, replacing the doc's earlier one.

        Returns the other doc whose approval already used the PO, in which case nothing is stored.
        Not INSERT OR REPLACE: on the PO index that would delete the other doc's approval.
        """
        try:
            with self._connect() as db:
                db.execute(
                    """INSERT INTO decisions VALUES (?, ?, ?, ?, ?)
                       ON CONFLICT (doc_id) DO UPDATE SET decision = excluded.decision,
                         po_number = excluded.po_number, reason = excluded.reason, decided_by = excluded.decided_by""",
                    (doc_id, decision, po_number, reason, decided_by),
                )
        except sqlite3.IntegrityError as error:
            if "decisions.po_number" not in str(error) or po_number is None:
                raise
            return self.po_used_by(po_number, doc_id)
        return None

    def log_correction(self, doc_id: str, field: str, old: str | None, new: str, reviewer: str) -> None:
        """Append a reviewer's field correction to the audit log."""
        with self._connect() as db:
            db.execute(
                "INSERT INTO corrections (doc_id, field, old_value, new_value, reviewer) VALUES (?, ?, ?, ?, ?)",
                (doc_id, field, old, new, reviewer),
            )


def _to_purchase_order(row: sqlite3.Row) -> PurchaseOrder:
    return PurchaseOrder(
        po_number=row["po_number"],
        vendor_id=row["vendor_id"],
        amount=Decimal(row["amount_cents"]) * CENT,
        currency=row["currency"],
        status=row["status"],
    )
