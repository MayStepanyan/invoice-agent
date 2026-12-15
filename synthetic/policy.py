"""The buyer's AP policy, written from the business rules and not from the agent's code.

Labels come from planting a case; `decide` replays the policy over the finished database, and the
generator refuses a label the policy disagrees with.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal

from rapidfuzz.distance import Levenshtein

TOLERANCE_PCT = Decimal("0.01")
TOLERANCE_ABS = Decimal("5.00")
CENT = Decimal("0.01")
MAX_PO_EDITS = 2  # a printed PO within this many edits of exactly one fitting open PO is a typo of it

APPROVE, REVIEW = "auto_approve", "review"
DUPLICATE = "duplicate_invoice"
NO_PO_PRINTED = "no_po_on_invoice"
NO_OPEN_PO = "no_open_po"
PO_NOT_OPEN = "po_not_open"
PO_TAKEN = "po_belongs_to_other_vendor_or_invoice"
CURRENCY_MISMATCH = "currency_mismatch"
AMOUNT_OUT_OF_TOLERANCE = "amount_out_of_tolerance"

_PREFIX = re.compile(r"^\s*P\.?\s*O\.?[\s:#-]*", re.IGNORECASE)


def printed_po(text: str | None) -> str | None:
    """`PO-<what follows the prefix>`, letters kept: "PO 55l2O3" -> "PO-55L2O3", "551203" -> "PO-551203"."""
    if not text:
        return None
    body = re.sub(r"[^0-9A-Za-z]", "", _PREFIX.sub("", text)).upper()
    return f"PO-{body}" if body else None


def tolerance(total: Decimal) -> Decimal:
    """Both limits apply, so the stricter wins; 1% is rounded down to the cent."""
    return min((total * TOLERANCE_PCT).quantize(CENT, ROUND_DOWN), TOLERANCE_ABS)


def within_tolerance(total: Decimal, amount: Decimal) -> bool:
    """Within 1% of the invoice total, capped at 5.00."""
    return abs(total - amount) <= tolerance(total)


@dataclass(frozen=True)
class PO:
    """A purchase order as the policy sees it."""

    po_number: str
    vendor_id: str
    amount: Decimal
    currency: str
    status: str


@dataclass(frozen=True)
class Bill:
    """What the policy reads off one invoice."""

    doc_id: str
    vendor_id: str
    invoice_number: str
    po: str | None  # printed_po of the printed text
    currency: str
    total: Decimal


@dataclass(frozen=True)
class Outcome:
    """The decision the policy says the agent should reach."""

    decision: str
    reason: str | None
    po_number: str | None  # the PO an approval pays against


def decide(bills: list[Bill], pos: list[PO]) -> dict[str, Outcome]:
    """Every bill's outcome, processed in the given order (each vendor's invoices by date).

    An approved invoice uses up its PO, so a later invoice printing the same PO is refused.
    """
    by_number = {po.po_number: po for po in pos}
    seen: set[tuple[str, str]] = set()
    used: set[str] = set()
    out = {}
    for bill in bills:
        outcome = decide_one(bill=bill, by_number=by_number, seen=seen, used=used)
        seen.add((bill.vendor_id, bill.invoice_number))
        if outcome.decision == APPROVE:
            used.add(outcome.po_number)  # type: ignore[arg-type]
        out[bill.doc_id] = outcome
    return out


def decide_one(bill: Bill, by_number: dict[str, PO], seen: set[tuple[str, str]], used: set[str]) -> Outcome:
    """The outcome of one bill given what came before it."""
    if (bill.vendor_id, bill.invoice_number) in seen:
        return Outcome(REVIEW, DUPLICATE, None)
    if bill.po is None:
        return Outcome(REVIEW, NO_PO_PRINTED, None)
    po = by_number.get(bill.po)
    if po is None:
        return fuzzy(bill=bill, by_number=by_number, used=used)
    if po.vendor_id != bill.vendor_id:
        return Outcome(REVIEW, PO_TAKEN, None)
    if po.status != "open":
        return Outcome(REVIEW, PO_NOT_OPEN, None)
    if po.po_number in used:
        return Outcome(REVIEW, PO_TAKEN, None)
    if po.currency != bill.currency:
        return Outcome(REVIEW, CURRENCY_MISMATCH, None)
    if not within_tolerance(bill.total, po.amount):
        return Outcome(REVIEW, AMOUNT_OUT_OF_TOLERANCE, None)
    return Outcome(APPROVE, None, po.po_number)


def fuzzy(bill: Bill, by_number: dict[str, PO], used: set[str]) -> Outcome:
    """A printed PO not in the table: the one open PO of this vendor a typo away that fits the bill."""
    assert bill.po is not None
    printed = bill.po.removeprefix("PO-")
    fits = [
        po
        for po in by_number.values()
        if po.vendor_id == bill.vendor_id
        and po.status == "open"
        and po.po_number not in used
        and po.currency == bill.currency
        and within_tolerance(bill.total, po.amount)
        and Levenshtein.distance(printed, po.po_number.removeprefix("PO-")) <= MAX_PO_EDITS
    ]
    if len(fits) == 1:
        return Outcome(APPROVE, None, fits[0].po_number)
    return Outcome(REVIEW, NO_OPEN_PO, None)
