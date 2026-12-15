"""Typed state of one invoice's run, and the contract between the graph and its reviewer."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, model_validator

from invoice_agent.domain.invoice import FieldName, Invoice
from invoice_agent.purchasing.models import PurchaseOrder
from invoice_agent.purchasing.po_matching import POCandidate, ReviewReason
from invoice_agent.purchasing.vendors import VendorCandidate
from invoice_agent.reading.reader import Extraction


class Decision(StrEnum):
    """What happened to the invoice in the end."""

    APPROVED = "approved"
    REJECTED = "rejected"


class POMatchMethod(StrEnum):
    """How the matched PO was found; anything but PRINTED means the printed number was not in the ledger."""

    PRINTED = "printed"
    REREAD = "reread"  # second OCR pass over the PO's box on a scan
    NEAR_NUMBER = "fuzzy"  # up to two typos off, corroborated by currency and amount


class VendorMatchInfo(BaseModel):
    """How the vendor was identified, for the reviewer and the trace."""

    method: Literal["exact", "fuzzy"]
    name: str | None = None  # the vendor-table name a fuzzy match landed on
    score: float | None = None


class InvoiceState(BaseModel):
    """Everything known about one invoice; the doc id doubles as the thread id."""

    doc_id: str
    path: str

    # Reading
    # None until read; a correction edits its raw fields.
    extraction: Extraction | None = None
    extraction_errors: list[str] = []
    verified: list[FieldName] = []  # fields a reviewer typed in
    invoice: Invoice | None = None
    # A PO printed on one of these pages gets a second, closer OCR read.
    scanned_pages: list[int] = []

    # Memory
    # Vendor named in the page text before the read, whose hints were used.
    hint_vendor_id: str | None = None
    hints: dict[str, str] = {}  # field -> hint line the read prompt carried

    # Matching
    vendor_id: str | None = None
    vendor_match: VendorMatchInfo | None = None
    po_number: str | None = None  # set only while this invoice holds the PO's claim
    po_match: POMatchMethod | None = None
    po_candidates: list[POCandidate] = []
    vendor_candidates: list[VendorCandidate] = []

    # Outcome
    reason: ReviewReason | None = None  # why the last check failed; None while all pass
    detail: str | None = None
    decision: Decision | None = None
    decided_by: str | None = None


class ReviewAction(StrEnum):
    """What a reviewer can do with an invoice in review."""

    APPROVE = "approve"
    REJECT = "reject"
    CORRECT = "correct"
    PICK_PO = "pick_po"  # a correction of po_number, named for what the reviewer does


class ReviewAnswer(BaseModel):
    """What a reviewer sends to resume a paused invoice."""

    action: ReviewAction
    reviewer: str
    field: FieldName | None = None
    value: str | None = None

    @model_validator(mode="after")
    def _correction_has_value(self) -> ReviewAnswer:
        if self.action is ReviewAction.PICK_PO:
            self.field = "po_number"
        if self.action in (ReviewAction.CORRECT, ReviewAction.PICK_PO) and (self.field is None or not self.value):
            raise ValueError(f"{self.action} needs a field and a value")
        return self


class ReviewRequest(BaseModel):
    """What the reviewer sees when the graph pauses: why, the fields with their page boxes, the evidence."""

    doc_id: str
    reason: ReviewReason | None
    detail: str | None
    invoice: Invoice | None  # None when the read fields did not validate; see `read`
    read: dict[str, str | None] | None  # the fields as the model read them
    vendor_id: str | None
    vendor_match: VendorMatchInfo | None
    purchase_order: PurchaseOrder | None
    po_match: POMatchMethod | None
    po_candidates: list[POCandidate]
    vendor_candidates: list[VendorCandidate]
    hints: dict[str, str]
    actions: list[ReviewAction] = list(ReviewAction)
