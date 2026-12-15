"""The buyer's purchasing data in SQLite: config, vendors and POs, plus the tables the agent writes.

One connection per call: graph nodes may run on worker threads, and a sqlite3 connection must stay
on the thread that opened it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from pydantic import BaseModel

from invoice_agent.schema import normalize_vendor

CENT = Decimal("0.01")

AGENT_TABLES = """
CREATE TABLE IF NOT EXISTS seen_invoices (
    vendor_id TEXT NOT NULL,
    invoice_number TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    PRIMARY KEY (vendor_id, invoice_number)
);
CREATE TABLE IF NOT EXISTS po_claims (
    po_number TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    doc_id TEXT PRIMARY KEY,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    po_number TEXT,
    reason TEXT,
    decided_by TEXT NOT NULL
);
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


class Vendor(BaseModel):
    vendor_id: str
    name: str
    currency: str


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    amount: Decimal
    currency: str
    status: str


class Tolerance(BaseModel):
    pct: Decimal
    abs: Decimal

    def limit(self, total: Decimal) -> Decimal:
        """Both limits apply, so the stricter wins; rounded down so the edge case never passes by a cent."""
        return min((total * self.pct).quantize(CENT, ROUND_DOWN), self.abs)


class Purchasing:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with self.connect() as db:
            db.executescript(AGENT_TABLES)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, isolation_level="IMMEDIATE")
        db.row_factory = sqlite3.Row
        try:
            with db:  # commit, or roll back on error
                yield db
        finally:
            db.close()

    def tolerance(self) -> Tolerance:
        with self.connect() as db:
            config = dict(db.execute("SELECT key, value FROM config").fetchall())
        return Tolerance(pct=Decimal(config["tolerance_pct"]), abs=Decimal(config["tolerance_abs"]))

    def vendor_by_name(self, name: str) -> Vendor | None:
        """Exact match on the normalized name; fuzzy matching is a later step."""
        key = normalize_vendor(name)
        with self.connect() as db:
            rows = db.execute("SELECT vendor_id, name, currency FROM vendors").fetchall()
        for row in rows:
            if normalize_vendor(row["name"]) == key:
                return Vendor(**dict(row))
        return None

    def vendors(self) -> list[tuple[str, str]]:
        with self.connect() as db:
            return [tuple(r) for r in db.execute("SELECT vendor_id, name FROM vendors ORDER BY vendor_id")]

    def vendor(self, vendor_id: str) -> Vendor | None:
        with self.connect() as db:
            row = db.execute("SELECT vendor_id, name, currency FROM vendors WHERE vendor_id = ?", (vendor_id,)).fetchone()
        return Vendor(**dict(row)) if row else None

    def open_pos(self, vendor_id: str, doc_id: str) -> list[PurchaseOrder]:
        """The vendor's open POs that no other invoice holds."""
        with self.connect() as db:
            rows = db.execute(
                """SELECT po_number, vendor_id, amount_cents, currency, status FROM purchase_orders
                   WHERE vendor_id = ? AND status = 'open'
                     AND po_number NOT IN (SELECT po_number FROM po_claims WHERE doc_id != ?)
                   ORDER BY po_number""",
                (vendor_id, doc_id),
            ).fetchall()
        return [self.row_to_po(r) for r in rows]

    def purchase_order(self, po_number: str) -> PurchaseOrder | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT po_number, vendor_id, amount_cents, currency, status FROM purchase_orders WHERE po_number = ?",
                (po_number,),
            ).fetchone()
        return self.row_to_po(row) if row else None

    @staticmethod
    def row_to_po(row: sqlite3.Row) -> PurchaseOrder:
        return PurchaseOrder(
            po_number=row["po_number"],
            vendor_id=row["vendor_id"],
            amount=Decimal(row["amount_cents"]) * CENT,
            currency=row["currency"],
            status=row["status"],
        )

    def register_invoice(self, vendor_id: str, invoice_number: str, doc_id: str) -> str | None:
        """Record that `doc_id` is this vendor's invoice `invoice_number`; the earlier doc if one was.

        Safe to rerun for the same doc, and after a correction drops the doc's old number.
        """
        with self.connect() as db:
            db.execute(
                "DELETE FROM seen_invoices WHERE doc_id = ? AND NOT (vendor_id = ? AND invoice_number = ?)",
                (doc_id, vendor_id, invoice_number),
            )
            db.execute("INSERT OR IGNORE INTO seen_invoices VALUES (?, ?, ?)", (vendor_id, invoice_number, doc_id))
            owner = db.execute(
                "SELECT doc_id FROM seen_invoices WHERE vendor_id = ? AND invoice_number = ?",
                (vendor_id, invoice_number),
            ).fetchone()["doc_id"]
        return owner if owner != doc_id else None

    def claim_po(self, po_number: str, doc_id: str) -> str:
        """Lock the PO for `doc_id`, dropping the doc's claim on any other PO; returns the holder.

        One transaction, so of two invoices claiming the same PO only the first gets it.
        """
        with self.connect() as db:
            db.execute("DELETE FROM po_claims WHERE doc_id = ? AND po_number != ?", (doc_id, po_number))
            db.execute("INSERT OR IGNORE INTO po_claims VALUES (?, ?)", (po_number, doc_id))
            return db.execute("SELECT doc_id FROM po_claims WHERE po_number = ?", (po_number,)).fetchone()["doc_id"]

    def release_claims(self, doc_id: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM po_claims WHERE doc_id = ?", (doc_id,))

    def record_decision(
        self, doc_id: str, decision: str, po_number: str | None, reason: str | None, decided_by: str
    ) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?)",
                (doc_id, decision, po_number, reason, decided_by),
            )

    def log_correction(self, doc_id: str, field: str, old: str | None, new: str, reviewer: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO corrections (doc_id, field, old_value, new_value, reviewer) VALUES (?, ?, ?, ?, ?)",
                (doc_id, field, old, new, reviewer),
            )
