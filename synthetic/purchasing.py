"""The buyer's purchasing data: purchase orders planted against the invoices, with the decision each invoice should get."""

from __future__ import annotations

import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from synthetic import policy
from synthetic.policy import CENT, TOLERANCE_ABS, TOLERANCE_PCT, printed_po, tolerance
from synthetic.vendors import CURRENCIES, Vendor

# The agent must use the same limits, so they are also written to the database's config table.
assert (TOLERANCE_PCT, TOLERANCE_ABS) == (Decimal("0.01"), Decimal("5.00"))

# Letters a vendor's system or typist prints for digits.
OCR_LOOKALIKES = {"0": "O", "1": "l", "2": "Z", "5": "S", "6": "G", "8": "B"}


@dataclass(frozen=True)
class Case:
    """A kind of invoice the planter can draw, and the decision it implies."""

    weight: float  # how often it is drawn; 0 for cases the document decides
    decision: str
    reason: str | None
    held_out: bool = False  # drawn only for test-split vendors, so test has kinds train and dev never show


CASES = {
    "match": Case(weight=44, decision="auto_approve", reason=None),
    "within_tolerance": Case(weight=8, decision="auto_approve", reason=None),
    "tolerance_edge": Case(weight=3, decision="auto_approve", reason=None),  # off by exactly the limit
    "po_typo_digit": Case(weight=3, decision="auto_approve", reason=None),
    "po_typo_transposed": Case(weight=2, decision="auto_approve", reason=None),
    "po_typo_two_digits": Case(weight=2, decision="auto_approve", reason=None),
    "near_po_decoy": Case(weight=4, decision="auto_approve", reason=None),  # a PO a digit away also fits
    "over_tolerance": Case(weight=6, decision="review", reason=policy.AMOUNT_OUT_OF_TOLERANCE),
    "over_tolerance_edge": Case(weight=3, decision="review", reason=policy.AMOUNT_OUT_OF_TOLERANCE),  # limit + 0.01
    "currency_mismatch": Case(weight=4, decision="review", reason=policy.CURRENCY_MISMATCH),
    "po_paid": Case(weight=4, decision="review", reason=policy.PO_NOT_OPEN),
    "po_missing": Case(weight=8, decision="review", reason=policy.NO_OPEN_PO),
    "lookalike_vendor_po": Case(weight=3, decision="review", reason=policy.PO_TAKEN),
    # Held out: the vendor printed the PO wrong in ways not seen in train or dev.
    "po_typo_dropped": Case(weight=6, decision="auto_approve", reason=None, held_out=True),
    "po_typo_extra": Case(weight=6, decision="auto_approve", reason=None, held_out=True),
    "po_typo_ocr": Case(weight=6, decision="auto_approve", reason=None, held_out=True),
    "near_po_no_real": Case(weight=6, decision="review", reason=policy.NO_OPEN_PO, held_out=True),
}
# Not drawn: the generated document already decides these.
FORCED_CASES = {
    "po_not_printed": Case(weight=0, decision="review", reason=policy.NO_PO_PRINTED),
    "po_of_other_invoice": Case(weight=0, decision="review", reason=policy.PO_TAKEN),
    "duplicate": Case(weight=0, decision="review", reason=policy.DUPLICATE),
}
# Cases whose printed PO text the generator rewrites in the PDF; the rest keep the printed PO and change the table.
REPRINTED = {"po_typo_dropped", "po_typo_extra", "po_typo_ocr"}


@dataclass(frozen=True)
class Invoice:
    """One generated invoice, before its POs are planted."""

    doc_id: str
    vendor: Vendor
    po_number: str | None  # printed_po of the printed text
    po_text: str  # the printed text, "" when none
    invoice_number: str
    total: Decimal
    issued_on: date
    held_out: bool = False  # a test-split vendor's invoice: may draw held-out cases
    duplicate_of: str | None = None


@dataclass(frozen=True)
class PurchaseOrder:
    """A PO row of the purchasing DB."""

    po_number: str
    vendor_id: str
    amount: Decimal
    currency: str
    status: str
    issued_on: date


@dataclass(frozen=True)
class Expected:
    """The label: decision, reason and PO the agent should end with."""

    case: str
    decision: str
    reason: str | None
    po_number: str | None  # the PO the invoice should end up matched to, if any

    @classmethod
    def of(cls, case: str, po_number: str | None) -> Expected:
        """The label for `case`."""
        rule = CASES.get(case) or FORCED_CASES[case]
        return cls(case=case, decision=rule.decision, reason=rule.reason, po_number=po_number)


@dataclass
class Planted:
    """Everything planted: POs and the expected outcome per invoice."""

    purchase_orders: list[PurchaseOrder] = field(default_factory=list)
    expected: dict[str, Expected] = field(default_factory=dict)
    reprints: dict[str, str] = field(default_factory=dict)  # doc_id -> PO text to print instead


def plant(invoices: list[Invoice], lookalikes: dict[str, str], seed: int) -> Planted:
    """One PO per invoice according to its drawn case, plus decoy POs per vendor; checked against the policy.

    `lookalikes` maps a vendor to its near-duplicate distractor in the vendor table.
    """
    # Date order is the order invoices arrive, so the first of two printing one PO is the one that owns it.
    originals = sorted((i for i in invoices if not i.duplicate_of), key=lambda i: (i.issued_on, i.doc_id))
    duplicates = [i for i in invoices if i.duplicate_of]
    planter = Planter(invoices=invoices, lookalikes=lookalikes, seed=seed)
    for invoice in originals + duplicates:
        planter.plant_invoice(invoice)
    planter.add_decoys(invoices)
    planted = planter.planted
    for duplicate in duplicates:
        if duplicate.duplicate_of in planted.reprints:
            planted.reprints[duplicate.doc_id] = planted.reprints[duplicate.duplicate_of]
    check_against_policy(invoices=invoices, planted=planted)
    return planted


class Planter:
    """Builds the POs invoice by invoice, keeping PO numbers unique."""

    def __init__(self, invoices: list[Invoice], lookalikes: dict[str, str], seed: int) -> None:
        self.rng = random.Random(seed)
        self.planted = Planted()
        self.lookalikes = lookalikes
        self.vendor_ids = sorted({i.vendor.vendor_id for i in invoices})
        self.taken = {i.po_number for i in invoices if i.po_number}
        self.owner: dict[str, str] = {}  # PO number -> the invoice it was planted for
        self.numbers: set[tuple[str, str]] = set()  # (vendor_id, invoice number) already billed
        # A PO printed on several invoices: its first invoice must pay against it cleanly.
        self.shared = {po for po, n in Counter(i.po_number for i in invoices if not i.duplicate_of).items() if n > 1}
        # Every case once first, so even a small demo set covers each path; then by weight.
        regular = [c for c, rule in CASES.items() if not rule.held_out]
        held = [c for c, rule in CASES.items() if rule.held_out]
        self.unseen = self.rng.sample(regular, len(regular))
        self.unseen_held = self.rng.sample(held, len(held))

    def plant_invoice(self, invoice: Invoice) -> None:
        """Plant the POs for one invoice and record its expected outcome."""
        number = (invoice.vendor.vendor_id, invoice.invoice_number)
        repeated = number in self.numbers
        self.numbers.add(number)
        if invoice.duplicate_of:
            original = self.planted.expected[invoice.duplicate_of]
            self.expect(invoice=invoice, case="duplicate", po_number=original.po_number)
        elif repeated:
            # Two documents drew the same invoice number: to the buyer the second is a resubmission.
            self.expect(invoice=invoice, case="duplicate", po_number=None)
        elif invoice.po_number is None:
            po_number = self.new_po_number()
            self.add_po(po_number=po_number, invoice=invoice, amount=invoice.total, currency=invoice.vendor.currency)
            self.expect(invoice=invoice, case="po_not_printed", po_number=po_number)
        elif invoice.po_number in self.owner:
            # The vendor printed a PO number that already belongs to another invoice.
            self.expect(invoice=invoice, case="po_of_other_invoice", po_number=None)
        else:
            self.owner[invoice.po_number] = invoice.doc_id
            case = "match" if invoice.po_number in self.shared else self.draw_case(held_out=invoice.held_out)
            self.plant_case(invoice=invoice, case=case)

    def draw_case(self, held_out: bool) -> str:
        """Next case, every case once before any repeats."""
        if held_out and self.unseen_held:
            return self.unseen_held.pop()
        if self.unseen:
            return self.unseen.pop()
        cases = [c for c, rule in CASES.items() if held_out or not rule.held_out]
        return self.rng.choices(cases, weights=[CASES[c].weight for c in cases])[0]

    def plant_case(self, invoice: Invoice, case: str) -> None:
        """The invoice's PO, changed so that matching it gives `case`."""
        assert invoice.po_number is not None
        po_number, amount, currency, status = invoice.po_number, invoice.total, invoice.vendor.currency, "open"
        vendor_id, expected_po = invoice.vendor.vendor_id, invoice.po_number
        limit = tolerance(invoice.total)
        sign = self.rng.choice([-1, 1])
        if case == "within_tolerance":
            amount = invoice.total + sign * CENT * self.rng.randint(1, max(1, int(limit / CENT)))
        elif case == "tolerance_edge":
            amount = invoice.total + sign * limit
        elif case == "over_tolerance":
            extra = (invoice.total * Decimal(str(self.rng.uniform(0.01, 0.15)))).quantize(CENT)
            amount = invoice.total + sign * (limit + CENT + extra)
        elif case == "over_tolerance_edge":
            amount = invoice.total + sign * (limit + CENT)
        elif case == "currency_mismatch":
            currency = self.rng.choice([c for c in CURRENCIES if c != currency])
        elif case == "po_paid":
            status = "paid"
        elif case == "po_typo_digit":
            po_number = expected_po = self.mutate(po_number, edits=1)
        elif case == "po_typo_two_digits":
            po_number = expected_po = self.mutate(po_number, edits=2)
        elif case == "po_typo_transposed":
            po_number = expected_po = self.transpose(po_number)
        elif case in REPRINTED:
            self.planted.reprints[invoice.doc_id] = self.reprint(invoice.po_text, case)
        elif case == "near_po_decoy":
            decoy_amount = invoice.total + sign * CENT * self.rng.randint(0, int(limit / CENT))
            self.add_po(self.mutate(po_number, edits=1), invoice=invoice, amount=decoy_amount, currency=currency)
        elif case == "near_po_no_real":
            factor = Decimal(str(1 + sign * self.rng.uniform(0.02, 0.10)))
            decoy_amount = (invoice.total * factor).quantize(CENT)
            self.add_po(self.mutate(po_number, edits=1), invoice=invoice, amount=decoy_amount, currency=currency)
        elif case == "lookalike_vendor_po":
            others = [v for v in self.vendor_ids if v != vendor_id]
            vendor_id = self.lookalikes.get(vendor_id) or self.rng.choice(others)

        if case in ("po_missing", "near_po_no_real"):
            self.expect(invoice=invoice, case=case, po_number=None)
            return
        self.add_po(po_number, invoice=invoice, amount=amount, currency=currency, status=status, vendor_id=vendor_id)
        self.expect(invoice=invoice, case=case, po_number=None if case == "lookalike_vendor_po" else expected_po)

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

    def add_po(
        self,
        po_number: str,
        invoice: Invoice,
        amount: Decimal,
        currency: str,
        status: str = "open",
        vendor_id: str | None = None,
    ) -> None:
        """A PO for the invoice's vendor (or `vendor_id`), issued 5 to 60 days before the invoice."""
        self.planted.purchase_orders.append(
            PurchaseOrder(
                po_number=po_number,
                vendor_id=vendor_id or invoice.vendor.vendor_id,
                amount=amount,
                currency=currency,
                status=status,
                issued_on=invoice.issued_on - timedelta(days=self.rng.randint(5, 60)),
            )
        )

    def expect(self, invoice: Invoice, case: str, po_number: str | None) -> None:
        """Record the expected outcome of one invoice."""
        self.planted.expected[invoice.doc_id] = Expected.of(case=case, po_number=po_number)

    def new_po_number(self) -> str:
        """A random unused PO number."""
        while (po_number := f"PO-{self.rng.randrange(10**6):06d}") in self.taken:
            pass
        self.taken.add(po_number)
        return po_number

    def claim(self, digits: str) -> str | None:
        """Reserve `PO-{digits}`, or None if taken."""
        po_number = f"PO-{digits}"
        if po_number in self.taken:
            return None
        self.taken.add(po_number)
        return po_number

    def mutate(self, po_number: str, edits: int) -> str:
        """An unused PO number with `edits` digits replaced, as a vendor's typo would give."""
        digits = po_number.removeprefix("PO-")
        while True:
            chars = list(digits)
            for i in self.rng.sample(range(len(chars)), edits):
                chars[i] = self.rng.choice([d for d in "0123456789" if d != digits[i]])
            if is_transposition(digits, "".join(chars)):
                continue  # that is the transposed kind, not two changed digits
            if claimed := self.claim("".join(chars)):
                return claimed

    def transpose(self, po_number: str) -> str:
        """Two neighbouring, different digits swapped; one digit changed if all digits are equal."""
        digits = po_number.removeprefix("PO-")
        spots = [i for i in range(len(digits) - 1) if digits[i] != digits[i + 1]]
        self.rng.shuffle(spots)
        for i in spots:
            if claimed := self.claim(digits[:i] + digits[i + 1] + digits[i] + digits[i + 2 :]):
                return claimed
        return self.mutate(po_number, edits=1)

    def reprint(self, text: str, case: str) -> str:
        """The printed PO text with its number dropping a digit, gaining one, or showing letters for digits."""
        start = max(i for i, c in enumerate(text) if not c.isdigit()) + 1 if not text.isdigit() else 0
        prefix, digits = text[:start], text[start:]
        assert digits.isdigit(), text
        if case == "po_typo_ocr":
            # Never the first digit: "PO" + "O..." would read as part of the prefix.
            spots = [i for i in range(1, len(digits)) if digits[i] in OCR_LOOKALIKES]
            if spots:
                chars = list(digits)
                for i in self.rng.sample(spots, min(len(spots), self.rng.choice([1, 2]))):
                    chars[i] = OCR_LOOKALIKES[digits[i]]
                return prefix + "".join(chars)
            case = "po_typo_dropped"
        i = self.rng.randrange(1, len(digits))
        if case == "po_typo_dropped":
            return prefix + digits[:i] + digits[i + 1 :]
        return prefix + digits[:i] + self.rng.choice("0123456789") + digits[i:]


def is_transposition(a: str, b: str) -> bool:
    """Whether `b` is `a` with two neighbouring digits swapped."""
    if len(a) != len(b):
        return False
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]


def check_against_policy(invoices: list[Invoice], planted: Planted) -> None:
    """Replay the AP policy over the planted POs; any disagreement with a planted label is a generator bug."""
    order = sorted(invoices, key=lambda i: (i.vendor.vendor_id, i.issued_on, i.doc_id))
    bills = [
        policy.Bill(
            doc_id=i.doc_id,
            vendor_id=i.vendor.vendor_id,
            invoice_number=i.invoice_number,
            po=printed_po(planted.reprints.get(i.doc_id, i.po_text)),
            currency=i.vendor.currency,
            total=i.total,
        )
        for i in order
    ]
    pos = [policy.PO(p.po_number, p.vendor_id, p.amount, p.currency, p.status) for p in planted.purchase_orders]
    assert len({p.po_number for p in pos}) == len(pos), "PO numbers must be unique"
    for doc_id, outcome in policy.decide(bills, pos).items():
        expected = planted.expected[doc_id]
        agrees = (outcome.decision, outcome.reason) == (expected.decision, expected.reason) and (
            outcome.decision != policy.APPROVE or outcome.po_number == expected.po_number
        )
        if not agrees:
            raise AssertionError(f"{doc_id}: planted {expected}, policy says {outcome}")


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
