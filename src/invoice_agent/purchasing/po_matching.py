"""Matching an invoice to a purchase order, and why an invoice cannot be auto-approved.

`ReviewReason` values equal the eval labels' `expected.reason`.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel

from invoice_agent.domain.invoice import INVOICE_FIELDS, Invoice
from invoice_agent.purchasing.models import PurchaseOrder, Tolerance

MIN_CONFIDENCE = 0.5  # field_confidence below this sends the invoice to review
CANDIDATE_WINDOW = Decimal("0.10")  # candidates shown to the reviewer: within 10% of the total
MAX_CANDIDATES = 3


class ReviewReason(StrEnum):
    """Why an invoice goes to a person instead of being approved."""

    # Labelled in the synthetic set
    DUPLICATE = "duplicate_invoice"
    NO_PO_PRINTED = "no_po_on_invoice"
    NO_OPEN_PO = "no_open_po"
    PO_NOT_OPEN = "po_not_open"
    PO_TAKEN = "po_belongs_to_other_vendor_or_invoice"
    CURRENCY_MISMATCH = "currency_mismatch"
    AMOUNT_OUT_OF_TOLERANCE = "amount_out_of_tolerance"
    # The agent's own: it cannot get far enough to check the labelled ones
    EXTRACTION_FAILED = "extraction_failed"
    UNKNOWN_VENDOR = "unknown_vendor"
    LOW_CONFIDENCE = "low_confidence"


class POCandidate(BaseModel):
    """An open PO offered to the reviewer when none matched."""

    po_number: str
    amount: Decimal
    currency: str
    within_tolerance: bool


class POMatcher:
    """The PO rules under the buyer's amount tolerance."""

    def __init__(self, tolerance: Tolerance) -> None:
        self.tolerance = tolerance

    def check_po(self, invoice: Invoice, vendor_id: str, po: PurchaseOrder | None) -> ReviewReason | None:
        """Checks that hold before the PO may be claimed: it exists, is this vendor's and is open."""
        if invoice.po_number is None:
            return ReviewReason.NO_PO_PRINTED
        if po is None:
            return ReviewReason.NO_OPEN_PO
        if po.vendor_id != vendor_id:
            return ReviewReason.PO_TAKEN
        if po.status != "open":
            return ReviewReason.PO_NOT_OPEN
        return None

    def check_amount(self, invoice: Invoice, po: PurchaseOrder) -> ReviewReason | None:
        """A different currency is a hard fail, never compared as an amount."""
        if invoice.currency.value != po.currency:
            return ReviewReason.CURRENCY_MISMATCH
        total = invoice.total_amount.value
        if abs(total - po.amount) > self.tolerance.limit(total):
            return ReviewReason.AMOUNT_OUT_OF_TOLERANCE
        return None

    def near_number(self, invoice: Invoice, open_pos: list[PurchaseOrder]) -> PurchaseOrder | None:
        """The one open PO a digit away from the printed number that also agrees on currency and amount.

        Corroboration keeps a typo from landing on a neighbouring PO; two such POs mean a person picks.
        """
        assert invoice.po_number is not None
        printed = invoice.po_number.value
        hits = [
            po for po in open_pos if one_digit_apart(po.po_number, printed) and self.check_amount(invoice, po) is None
        ]
        return hits[0] if len(hits) == 1 else None

    def candidates(self, invoice: Invoice, open_pos: list[PurchaseOrder]) -> list[POCandidate]:
        """POs to show the reviewer when none matched: same currency, closest amounts first."""
        total = invoice.total_amount.value
        near = [
            po
            for po in open_pos
            if po.currency == invoice.currency.value and abs(po.amount - total) <= total * CANDIDATE_WINDOW
        ]
        near.sort(key=lambda po: abs(po.amount - total))
        return [
            POCandidate(
                po_number=po.po_number,
                amount=po.amount,
                currency=po.currency,
                within_tolerance=abs(po.amount - total) <= self.tolerance.limit(total),
            )
            for po in near[:MAX_CANDIDATES]
        ]


def low_confidence_fields(invoice: Invoice) -> list[str]:
    """Fields read with confidence below MIN_CONFIDENCE, in INVOICE_FIELDS order."""
    fields = {name: getattr(invoice, name) for name in INVOICE_FIELDS}
    return [name for name, field in fields.items() if field is not None and field.confidence < MIN_CONFIDENCE]


def one_digit_apart(a: str, b: str) -> bool:
    """Same length and one digit replaced, or two neighbouring digits swapped: the usual typos."""
    if len(a) != len(b) or a == b:
        return False
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) == 1:
        return True
    i, j = diff if len(diff) == 2 else (0, 0)
    return j == i + 1 and a[i] == b[j] and a[j] == b[i]
