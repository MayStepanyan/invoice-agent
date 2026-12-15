"""Why an invoice cannot be auto-approved. Reason values equal the eval labels' `expected.reason`."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from invoice_agent.purchasing import PurchaseOrder, Tolerance
from invoice_agent.schema import Invoice

MIN_CONFIDENCE = 0.5  # field_confidence below this sends the invoice to review
CANDIDATE_WINDOW = Decimal("0.10")  # candidates shown to the reviewer: within 10% of the total
MAX_CANDIDATES = 3


class Reason(StrEnum):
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


def check_po(invoice: Invoice, vendor_id: str, po: PurchaseOrder | None) -> Reason | None:
    """Checks that hold before the PO may be claimed: it exists, is this vendor's and is open."""
    if invoice.po_number is None:
        return Reason.NO_PO_PRINTED
    if po is None:
        return Reason.NO_OPEN_PO
    if po.vendor_id != vendor_id:
        return Reason.PO_TAKEN
    if po.status != "open":
        return Reason.PO_NOT_OPEN
    return None


def check_amount(invoice: Invoice, po: PurchaseOrder, tolerance: Tolerance) -> Reason | None:
    """A different currency is a hard fail, never compared as an amount."""
    if invoice.currency.value != po.currency:
        return Reason.CURRENCY_MISMATCH
    total = invoice.total_amount.value
    if abs(total - po.amount) > tolerance.limit(total):
        return Reason.AMOUNT_OUT_OF_TOLERANCE
    return None


def low_confidence_fields(invoice: Invoice) -> list[str]:
    fields = {
        "po_number": invoice.po_number,
        "invoice_number": invoice.invoice_number,
        "vendor_name": invoice.vendor_name,
        "currency": invoice.currency,
        "total_amount": invoice.total_amount,
    }
    return [name for name, f in fields.items() if f is not None and f.confidence < MIN_CONFIDENCE]


def one_digit_apart(a: str, b: str) -> bool:
    """Same length and one digit replaced, or two neighbouring digits swapped: the usual typos."""
    if len(a) != len(b) or a == b:
        return False
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) == 1:
        return True
    i, j = diff if len(diff) == 2 else (0, 0)
    return j == i + 1 and a[i] == b[j] and a[j] == b[i]


def fuzzy_po(invoice: Invoice, open_pos: list[PurchaseOrder], tolerance: Tolerance) -> PurchaseOrder | None:
    """The one open PO a digit away from the printed number that also agrees on currency and amount.

    Corroboration keeps a typo from landing on a neighbouring PO; two such POs mean a person picks.
    """
    assert invoice.po_number is not None
    printed = invoice.po_number.value
    hits = [
        po for po in open_pos
        if one_digit_apart(po.po_number, printed) and check_amount(invoice=invoice, po=po, tolerance=tolerance) is None
    ]
    return hits[0] if len(hits) == 1 else None


def candidates(invoice: Invoice, open_pos: list[PurchaseOrder], tolerance: Tolerance) -> list[dict[str, str | bool]]:
    """POs to show the reviewer when none matched: same currency, closest amounts first."""
    total = invoice.total_amount.value
    near = [
        po for po in open_pos
        if po.currency == invoice.currency.value and abs(po.amount - total) <= total * CANDIDATE_WINDOW
    ]
    near.sort(key=lambda po: abs(po.amount - total))
    return [
        {
            "po_number": po.po_number,
            "amount": str(po.amount),
            "currency": po.currency,
            "within_tolerance": abs(po.amount - total) <= tolerance.limit(total),
        }
        for po in near[:MAX_CANDIDATES]
    ]
