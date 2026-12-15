"""The invoice graph: read, check against purchasing, approve or pause for review."""

from __future__ import annotations

from decimal import Decimal
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from invoice_agent.agent.state import (
    Decision,
    InvoiceState,
    POMatchMethod,
    ReviewAction,
    ReviewAnswer,
    ReviewRequest,
    VendorMatchInfo,
)
from invoice_agent.config import open_db
from invoice_agent.domain.invoice import Invoice, canonical_po
from invoice_agent.memory.vendor_memory import VendorMemory
from invoice_agent.purchasing.database import PurchasingDB
from invoice_agent.purchasing.models import PurchaseOrder
from invoice_agent.purchasing.po_matching import (
    POMatcher,
    ReviewReason,
    low_confidence_fields,
)
from invoice_agent.purchasing.vendors import FuzzyVendorIndex, VendorMatcher
from invoice_agent.reading.document import Document, load_document, reread_region
from invoice_agent.reading.llm import (
    ClaudeFieldReader,
    FieldReader,
    RawFields,
    RefusedError,
)
from invoice_agent.reading.reader import Extraction, InvoiceReader

Update = dict[str, Any]


class InvoiceWorkflow:
    """Graph nodes as methods over the purchasing DB, the vendor matcher and the reader.

    Vendor memory comes from the graph's store (`runtime.store`); no store, no memory.
    """

    def __init__(self, db: PurchasingDB, field_reader: FieldReader | None = None) -> None:
        self.db = db
        self.vendors = VendorMatcher(FuzzyVendorIndex(db.vendors()))
        self._field_reader = field_reader

    @classmethod
    def create(cls, db_path: str | Path | None = None, field_reader: FieldReader | None = None) -> InvoiceWorkflow:
        """Workflow over the purchasing DB at `db_path`, else over the configured working DB."""
        return cls(PurchasingDB(Path(db_path)) if db_path else open_db(), field_reader)

    @cached_property
    def reader(self) -> InvoiceReader:
        """Built on first use: compiling the graph for tests or Studio needs no API key."""
        return InvoiceReader(self._field_reader or ClaudeFieldReader())

    def compile(self, checkpointer: Any = None, store: BaseStore | None = None) -> CompiledStateGraph:
        """The LangGraph graph; pass a store to turn vendor memory on."""
        graph = StateGraph(InvoiceState)
        for name in (
            "extract",
            "validate",
            "identify_vendor",
            "check_duplicate",
            "match_po",
            "review",
            "approve",
            "reject",
        ):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "extract")
        graph.add_edge("extract", "validate")
        for node, nxt in [
            ("validate", "identify_vendor"),
            ("identify_vendor", "check_duplicate"),
            ("check_duplicate", "match_po"),
            ("match_po", "approve"),
        ]:
            graph.add_conditional_edges(node, _next_or_review(nxt), [nxt, "review"])
        graph.add_edge("approve", END)
        graph.add_edge("reject", END)
        return graph.compile(checkpointer=checkpointer, store=store)

    # Nodes

    def extract(self, state: InvoiceState, runtime: Runtime) -> Update:
        """Name the vendor from the page text to load its hints, then read. Skipped if fields came in."""
        if state.extraction is not None:
            return {}
        document = _load(state.path)
        vendor = self.vendors.find_in_text(document.pages[0].text.splitlines())
        hints = VendorMemory(runtime.store).served_hints(vendor.vendor_id) if runtime.store and vendor else []
        update: Update = {
            "scanned_pages": document.scanned_pages,
            "hint_vendor_id": vendor.vendor_id if vendor else None,
            "hints": {h.field: h.render() for h in hints},
        }
        try:
            extraction = self.reader.read(document, hints=VendorMemory.prompt_notes(hints))
        except (RefusedError, ValueError) as error:
            return update | {"extraction_errors": [str(error)]}
        return update | {"extraction": extraction}

    def validate(self, state: InvoiceState) -> Update:
        """Parse and validate. Reruns after each correction, so it clears the last failure."""
        if state.extraction is None:
            return _fail(
                ReviewReason.EXTRACTION_FAILED,
                "; ".join(state.extraction_errors),
                invoice=None,
            )
        built = InvoiceReader.build(state.extraction, verified=frozenset(state.verified))
        if built.invoice is None:
            return _fail(
                ReviewReason.EXTRACTION_FAILED,
                "; ".join(built.errors),
                invoice=None,
                extraction_errors=built.errors,
            )
        return {
            "invoice": built.invoice,
            "extraction_errors": [],
            "reason": None,
            "detail": None,
        }

    def identify_vendor(self, state: InvoiceState) -> Update:
        """Exact vendor-table name, else a fuzzy match that is clearly ahead of the runner-up."""
        name = _invoice(state).vendor_name.value
        if vendor := self.db.vendor_by_name(name):
            return {
                "vendor_id": vendor.vendor_id,
                "vendor_match": VendorMatchInfo(method="exact"),
                "vendor_candidates": [],
            }
        match = self.vendors.match(name)
        if match.vendor is None:
            return _fail(
                ReviewReason.UNKNOWN_VENDOR,
                f"{name!r} matches no vendor clearly",
                vendor_id=None,
                vendor_candidates=match.candidates,
            )
        info = VendorMatchInfo(method="fuzzy", name=match.vendor.name, score=round(match.vendor.score, 3))
        return {
            "vendor_id": match.vendor.vendor_id,
            "vendor_match": info,
            "vendor_candidates": [],
        }

    def check_duplicate(self, state: InvoiceState) -> Update:
        """Same vendor and invoice number seen on another document -> review."""
        assert state.vendor_id
        earlier = self.db.register_invoice(state.vendor_id, _invoice(state).invoice_number.value, state.doc_id)
        if earlier:
            return _fail(ReviewReason.DUPLICATE, f"same vendor and invoice number as {earlier}")
        return {}

    def match_po(self, state: InvoiceState) -> Update:
        """Find and claim the PO, then compare currency and amount. The claim holds through review."""
        invoice, doc_id, vendor_id = _invoice(state), state.doc_id, state.vendor_id
        assert vendor_id
        matcher = POMatcher(self.db.tolerance())
        po, how = self._find_po(state, invoice, matcher)

        if reason := matcher.check_po(invoice, vendor_id, po):
            self.db.release_claims(doc_id)
            candidates = matcher.candidates(invoice, self.db.open_purchase_orders(vendor_id, doc_id))
            return _fail(
                reason,
                po.po_number if po else None,
                po_number=None,
                po_match=None,
                po_candidates=candidates,
            )
        assert po is not None

        found: Update = {
            "po_number": po.po_number,
            "po_match": how,
            "po_candidates": [],
        }
        if (holder := self.db.claim(po.po_number, doc_id)) != doc_id:
            return _fail(
                ReviewReason.PO_TAKEN,
                f"{po.po_number} is claimed by {holder}",
                **found | {"po_number": None},
            )
        if reason := matcher.check_amount(invoice, po):
            detail = f"invoice {invoice.total_amount.value} {invoice.currency.value}, PO {po.amount} {po.currency}"
            return _fail(reason, detail, **found)
        if low := low_confidence_fields(invoice):
            return _fail(ReviewReason.LOW_CONFIDENCE, ", ".join(low), **found)
        return found

    def review(
        self, state: InvoiceState, runtime: Runtime
    ) -> Command[Literal["approve", "reject", "validate", "review"]]:
        """Pause for a reviewer. Reruns from the top on resume, so nothing before `interrupt` writes."""
        reply = interrupt(self._review_request(state).model_dump(mode="json"))
        try:
            answer = ReviewAnswer.model_validate(reply)
        except ValidationError as error:
            return Command(
                goto="review",
                update={"detail": f"invalid review answer: {error.errors()[0]['msg']}"},
            )
        if answer.action is ReviewAction.APPROVE:
            return Command(goto="approve", update={"decided_by": answer.reviewer})
        if answer.action is ReviewAction.REJECT:
            return Command(goto="reject", update={"decided_by": answer.reviewer})
        return Command(goto="validate", update=self._apply_correction(state, answer, runtime.store))

    def approve(self, state: InvoiceState, runtime: Runtime) -> Update:
        """Record the approval; hints served and not corrected count as confirmed."""
        decided_by = state.decided_by or "agent"
        unchanged_hints = set(state.hints) - set(state.verified)
        if runtime.store and unchanged_hints and state.vendor_id == state.hint_vendor_id:
            assert state.vendor_id
            VendorMemory(runtime.store).confirm(state.vendor_id, unchanged_hints, state.doc_id)
        self.db.record_decision(state.doc_id, Decision.APPROVED, state.po_number, state.reason, decided_by)
        return {"decision": Decision.APPROVED, "decided_by": decided_by}

    def reject(self, state: InvoiceState) -> Update:
        """Record the rejection and free any PO this invoice claimed."""
        self.db.release_claims(state.doc_id)
        self.db.record_decision(
            state.doc_id,
            Decision.REJECTED,
            None,
            state.reason,
            state.decided_by or "unknown",
        )
        return {"decision": Decision.REJECTED, "po_number": None}

    # Helpers

    def _find_po(
        self, state: InvoiceState, invoice: Invoice, matcher: POMatcher
    ) -> tuple[PurchaseOrder | None, POMatchMethod | None]:
        """Printed number, else a closer OCR read of a scanned PO box, else the one PO a digit away."""
        if invoice.po_number is None:
            return None, None
        if po := self.db.purchase_order(invoice.po_number.value):
            return po, POMatchMethod.PRINTED
        if (reread := _reread_po(state, invoice)) and (po := self.db.purchase_order(reread)):
            return po, POMatchMethod.REREAD
        assert state.vendor_id
        if po := matcher.near_number(invoice, self.db.open_purchase_orders(state.vendor_id, state.doc_id)):
            return po, POMatchMethod.NEAR_NUMBER
        return None, None

    def _apply_correction(self, state: InvoiceState, answer: ReviewAnswer, store: BaseStore | None) -> Update:
        """Log the correction, teach vendor memory, and put the value into the read fields."""
        assert answer.field and answer.value
        extraction = state.extraction or Extraction(
            raw=RawFields(**dict.fromkeys(RawFields.model_fields)),
            citations=None,
            locations={},
        )
        wrong = getattr(extraction.raw, answer.field)
        self.db.log_correction(state.doc_id, answer.field, wrong, answer.value, answer.reviewer)
        vendor_id = state.vendor_id or state.hint_vendor_id
        if store and vendor_id and Path(state.path).is_file():
            VendorMemory(store).observe(
                vendor_id,
                _load(state.path),
                state.doc_id,
                answer.field,
                wrong,
                answer.value,
                answer.reviewer,
            )
        raw = extraction.raw.model_copy(update={answer.field: answer.value})
        return {
            "extraction": extraction.model_copy(update={"raw": raw}),
            "verified": sorted({*state.verified, answer.field}),
        }

    def _review_request(self, state: InvoiceState) -> ReviewRequest:
        po_number = state.po_number or (
            state.invoice.po_number.value if state.invoice and state.invoice.po_number else None
        )
        return ReviewRequest(
            doc_id=state.doc_id,
            reason=state.reason,
            detail=state.detail,
            invoice=state.invoice,
            read=state.extraction.raw.model_dump() if state.extraction else None,
            vendor_id=state.vendor_id,
            vendor_match=state.vendor_match,
            purchase_order=self.db.purchase_order(po_number) if po_number else None,
            po_match=state.po_match,
            po_candidates=state.po_candidates,
            vendor_candidates=state.vendor_candidates,
            hints=state.hints,
        )


def new_invoice(doc_id: str, path: str | Path) -> InvoiceState:
    """Initial state for one PDF; `doc_id` is also the thread id."""
    return InvoiceState(doc_id=doc_id, path=str(path))


def checkpoint_serializer() -> JsonPlusSerializer:
    """Allow the state's own types back out of a checkpoint; LangGraph will block unlisted ones."""
    return JsonPlusSerializer(allowed_msgpack_modules=_state_types())


def _state_types() -> list[type]:
    # Every class InvoiceState can hold; tests run LangGraph in strict mode to catch a missing one.
    from invoice_agent.agent import state as s
    from invoice_agent.domain import invoice as i
    from invoice_agent.purchasing import po_matching as p
    from invoice_agent.purchasing import vendors as v
    from invoice_agent.reading import llm, locate, reader

    located = [i.LocatedField[str], i.LocatedField[Decimal]]
    return [
        s.InvoiceState,
        s.Decision,
        s.POMatchMethod,
        s.VendorMatchInfo,
        i.Invoice,
        *located,
        p.ReviewReason,
        p.POCandidate,
        v.VendorCandidate,
        reader.Extraction,
        llm.RawFields,
        llm.Citations,
        llm.Citation,
        locate.Location,
        locate.LocateMethod,
    ]


def memory_checkpointer() -> InMemorySaver:
    """In-memory checkpointer that can serialize `InvoiceState`."""
    return InMemorySaver(serde=checkpoint_serializer())


def _fail(reason: ReviewReason, detail: str | None = None, **update: Any) -> Update:
    return {"reason": reason, "detail": detail, **update}


def _invoice(state: InvoiceState) -> Invoice:
    assert state.invoice is not None, "validate runs before this node"
    return state.invoice


def _next_or_review(next_node: str):
    def route(state: InvoiceState) -> str:
        return "review" if state.reason else next_node

    route.__name__ = f"to_{next_node}"
    return route


@lru_cache(maxsize=8)
def _load(path: str) -> Document:
    # Extraction and a later correction both need the words; OCR takes seconds a page.
    return load_document(path)


def _reread_po(state: InvoiceState, invoice: Invoice) -> str | None:
    field = invoice.po_number
    if field is None or field.page not in state.scanned_pages or field.bbox is None:
        return None
    po = canonical_po(reread_region(state.path, field.page, field.bbox))
    return po if po and po != field.value else None
