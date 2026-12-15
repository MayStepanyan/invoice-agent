"""The buyer's purchasing data: purchase orders planted against the invoices, with the decision each invoice should get."""

from __future__ import annotations

import random
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from synthetic.vendors import CURRENCIES, Vendor

# The agent must use the same limits, so they are also written to the database's config table.
TOLERANCE_PCT = Decimal("0.01")
TOLERANCE_ABS = Decimal("5.00")
CENT = Decimal("0.01")


@dataclass(frozen=True)
class Case:
    weight: float  # how often it is drawn; 0 for cases the document decides
    decision: str
    reason: str | None


CASES = {
    "match": Case(weight=55, decision="auto_approve", reason=None),
    "within_tolerance": Case(weight=10, decision="auto_approve", reason=None),
    "po_typo": Case(weight=7, decision="auto_approve", reason=None),
    "over_tolerance": Case(weight=8, decision="review", reason="amount_out_of_tolerance"),
    "currency_mismatch": Case(weight=5, decision="review", reason="currency_mismatch"),
    "po_paid": Case(weight=5, decision="review", reason="po_not_open"),
    "po_missing": Case(weight=10, decision="review", reason="no_open_po"),
}
# Not drawn: the generated document already decides these.
FORCED_CASES = {
    "po_not_printed": Case(weight=0, decision="review", reason="no_po_on_invoice"),
    "po_of_other_invoice": Case(weight=0, decision="review", reason="po_belongs_to_other_vendor_or_invoice"),
    "duplicate": Case(weight=0, decision="review", reason="duplicate_invoice"),
}


@dataclass(frozen=True)
class Invoice:
    doc_id: str
    vendor: Vendor
    po_number: str | None  # canonical form of the printed PO
    total: Decimal
    issued_on: date
    duplicate_of: str | None = None


@dataclass(frozen=True)
class PurchaseOrder:
    po_number: str
    vendor_id: str
    amount: Decimal
    currency: str
    status: str
    issued_on: date


@dataclass(frozen=True)
class Expected:
    case: str
    decision: str
    reason: str | None
    po_number: str | None  # the PO the invoice should end up matched to, if any

    @classmethod
    def of(cls, case: str, po_number: str | None) -> Expected:
        rule = CASES.get(case) or FORCED_CASES[case]
        return cls(case=case, decision=rule.decision, reason=rule.reason, po_number=po_number)


@dataclass
class Planted:
    purchase_orders: list[PurchaseOrder] = field(default_factory=list)
    expected: dict[str, Expected] = field(default_factory=dict)


def canonical_po(printed: str) -> str | None:
    """`PO-<digits>`. Kept apart from the agent's own copy so a bug there cannot leak into the labels."""
    digits = re.sub(r"\D", "", printed)
    return f"PO-{digits}" if digits else None


def tolerance(total: Decimal) -> Decimal:
    """An amount passes if it is within both limits, so the stricter one applies."""
    return min((total * TOLERANCE_PCT).quantize(CENT, ROUND_DOWN), TOLERANCE_ABS)


def plant(invoices: list[Invoice], seed: int) -> Planted:
    """One PO per invoice according to its drawn case, plus decoy POs per vendor.

    Pass originals before their duplicates: a duplicate's expected PO comes from its original.
    """
    planter = Planter(invoices=invoices, seed=seed)
    for invoice in invoices:
        planter.plant_invoice(invoice)
    planter.add_decoys(invoices)
    return planter.planted


class Planter:
    """Builds the POs invoice by invoice, keeping PO numbers unique."""

    def __init__(self, invoices: list[Invoice], seed: int) -> None:
        self.rng = random.Random(seed)
        self.planted = Planted()
        self.taken = {i.po_number for i in invoices if i.po_number}
        self.owner: dict[str, str] = {}  # PO number -> the invoice it was planted for
        # Every case once first, so even a small demo set covers each path; then by weight.
        self.unseen = self.rng.sample(list(CASES), len(CASES))

    def plant_invoice(self, invoice: Invoice) -> None:
        if invoice.duplicate_of:
            original = self.planted.expected[invoice.duplicate_of]
            self.expect(invoice=invoice, case="duplicate", po_number=original.po_number)
        elif invoice.po_number is None:
            po_number = self.new_po_number()
            self.add_po(po_number=po_number, invoice=invoice, amount=invoice.total, currency=invoice.vendor.currency)
            self.expect(invoice=invoice, case="po_not_printed", po_number=po_number)
        elif invoice.po_number in self.owner:
            # The vendor printed a PO number that already belongs to another invoice.
            self.expect(invoice=invoice, case="po_of_other_invoice", po_number=None)
        else:
            self.owner[invoice.po_number] = invoice.doc_id
            self.plant_case(invoice=invoice, case=self.draw_case())

    def draw_case(self) -> str:
        if self.unseen:
            return self.unseen.pop()
        return self.rng.choices(list(CASES), weights=[c.weight for c in CASES.values()])[0]

    def plant_case(self, invoice: Invoice, case: str) -> None:
        """The invoice's PO, changed so that matching it gives `case`."""
        assert invoice.po_number is not None
        po_number, amount, currency, status = invoice.po_number, invoice.total, invoice.vendor.currency, "open"
        limit = tolerance(invoice.total)
        sign = self.rng.choice([-1, 1])
        if case == "within_tolerance":
            amount = invoice.total + sign * CENT * self.rng.randint(1, max(1, int(limit / CENT)))
        elif case == "over_tolerance":
            extra = (invoice.total * Decimal(str(self.rng.uniform(0.01, 0.15)))).quantize(CENT)
            amount = invoice.total + sign * (limit + CENT + extra)
        elif case == "currency_mismatch":
            currency = self.rng.choice([c for c in CURRENCIES if c != currency])
        elif case == "po_paid":
            status = "paid"
        elif case == "po_typo":
            po_number = self.one_digit_off(po_number)

        if case == "po_missing":
            self.expect(invoice=invoice, case=case, po_number=None)
            return
        self.add_po(po_number=po_number, invoice=invoice, amount=amount, currency=currency, status=status)
        self.expect(invoice=invoice, case=case, po_number=po_number)

    def add_decoys(self, invoices: list[Invoice]) -> None:
        """Open POs that must not match: random ones per vendor, and near-amount ones for candidate search."""
        by_vendor: dict[str, list[Invoice]] = defaultdict(list)
        for invoice in invoices:
            if not invoice.duplicate_of:
                by_vendor[invoice.vendor.vendor_id].append(invoice)
        for vendor_invoices in by_vendor.values():
            for _ in range(max(2, len(vendor_invoices) // 2)):
                invoice = self.rng.choice(vendor_invoices)
                self.add_po(
                    po_number=self.new_po_number(),
                    invoice=invoice,
                    amount=Decimal(str(round(self.rng.uniform(50, 20000), 2))),
                    currency=invoice.vendor.currency,
                    status=self.rng.choice(["open", "open", "paid"]),
                )
            for invoice in vendor_invoices:
                if self.rng.random() < 0.3:
                    factor = Decimal(str(1 + self.rng.choice([-1, 1]) * self.rng.uniform(0.02, 0.10)))
                    self.add_po(
                        po_number=self.new_po_number(),
                        invoice=invoice,
                        amount=(invoice.total * factor).quantize(CENT),
                        currency=invoice.vendor.currency,
                    )

    def add_po(self, po_number: str, invoice: Invoice, amount: Decimal, currency: str, status: str = "open") -> None:
        """A PO for the invoice's vendor, issued 5 to 60 days before the invoice."""
        self.planted.purchase_orders.append(
            PurchaseOrder(
                po_number=po_number,
                vendor_id=invoice.vendor.vendor_id,
                amount=amount,
                currency=currency,
                status=status,
                issued_on=invoice.issued_on - timedelta(days=self.rng.randint(5, 60)),
            )
        )

    def expect(self, invoice: Invoice, case: str, po_number: str | None) -> None:
        self.planted.expected[invoice.doc_id] = Expected.of(case=case, po_number=po_number)

    def new_po_number(self) -> str:
        while (po_number := f"PO-{self.rng.randrange(10**6):06d}") in self.taken:
            pass
        self.taken.add(po_number)
        return po_number

    def one_digit_off(self, po_number: str) -> str:
        """An unused PO number one digit away from `po_number`, as a vendor's typo would give."""
        digits = po_number.removeprefix("PO-")
        while True:
            i = self.rng.randrange(len(digits))
            replacement = self.rng.choice([d for d in "0123456789" if d != digits[i]])
            typo = f"PO-{digits[:i]}{replacement}{digits[i + 1 :]}"
            if typo not in self.taken:
                self.taken.add(typo)
                return typo


def write_sqlite(path: Path, vendors: list[Vendor], planted: Planted) -> None:
    """The purchasing database as the agent will query it: config, vendors and purchase_orders tables."""
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE vendors (
                vendor_id TEXT PRIMARY KEY, name TEXT NOT NULL, tax_id TEXT NOT NULL,
                address TEXT NOT NULL, currency TEXT NOT NULL
            );
            CREATE TABLE purchase_orders (
                po_number TEXT PRIMARY KEY,
                vendor_id TEXT NOT NULL REFERENCES vendors(vendor_id),
                amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                currency TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('open', 'paid')),
                issued_on TEXT NOT NULL
            );
            """
        )
        db.executemany(
            "INSERT INTO config VALUES (?, ?)",
            [("tolerance_pct", str(TOLERANCE_PCT)), ("tolerance_abs", str(TOLERANCE_ABS))],
        )
        db.executemany(
            "INSERT INTO vendors VALUES (?, ?, ?, ?, ?)",
            [(v.vendor_id, v.name, v.tax_id, v.address, v.currency) for v in vendors],
        )
        db.executemany(
            "INSERT INTO purchase_orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                (p.po_number, p.vendor_id, int(p.amount / CENT), p.currency, p.status, p.issued_on.isoformat())
                for p in planted.purchase_orders
            ],
        )
