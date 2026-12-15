"""One invoice through the AP checks: extract, identify the vendor, catch duplicates, match the PO.

Any failed check pauses the run in `review` with a LangGraph interrupt; the reviewer's answer
approves, rejects, or corrects a field and reruns the checks. State holds only JSON values, so the
checkpointer never pickles model objects.

With a store (`build(store=...)`, or the one `langgraph dev` brings), corrections teach vendor
hints (`invoice_agent.memory`) that later reads of the same vendor get in their prompt.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError, model_validator

from invoice_agent import document as doc
from invoice_agent import memory
from invoice_agent.extract import ClaudeExtractor, Extractor, RawFields, RefusedError
from invoice_agent.locate import Location
from invoice_agent.matching import (
    Reason,
    candidates,
    check_amount,
    check_po,
    fuzzy_po,
    low_confidence_fields,
)
from invoice_agent.pipeline import build_invoice, read_and_locate
from invoice_agent.purchasing import Purchasing
from invoice_agent.schema import Invoice, canonical_po
from invoice_agent.vendors import FuzzIndex, find_in_lines, identify

FROZEN_DB = "data/synthetic/purchasing.sqlite"
DEFAULT_DB = "data/agent/purchasing.sqlite"  # the agent writes claims and decisions; the frozen copy stays as generated


@dataclass
class Context:
    db_path: str = DEFAULT_DB
    extractor: Any = None  # an Extractor, None for Claude; Any so Studio can build a schema of the context

    @property
    def purchasing(self) -> Purchasing:
        return open_purchasing(self.db_path)

    @property
    def vendor_index(self) -> FuzzIndex:
        return vendor_index(self.db_path)

    def get_extractor(self) -> Extractor:
        return self.extractor or ClaudeExtractor()


@cache
def vendor_index(path: str) -> FuzzIndex:
    """rapidfuzz, not Milvus: `evals.vendors` found it more accurate and far faster on this table."""
    return FuzzIndex(open_purchasing(path).vendors())


@cache
def open_purchasing(path: str) -> Purchasing:
    if path == DEFAULT_DB and not Path(path).exists():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FROZEN_DB, path)
    return Purchasing(path)


@lru_cache(maxsize=8)
def load_document(path: str) -> doc.Document:
    """Extraction and a later correction both need the words; OCR takes seconds per page."""
    return doc.load(path)


class State(TypedDict, total=False):
    doc_id: str  # also the thread id
    path: str
    raw: dict[str, str | None] | None  # RawFields; a correction edits it here
    locations: dict[str, dict[str, Any] | None]
    verified: list[str]  # fields a reviewer typed in
    invoice: dict[str, Any] | None  # Invoice, JSON mode
    errors: list[str]
    scanned_pages: list[int]  # pages read by OCR; a PO on one gets a second, closer read
    vendor_id: str | None
    vendor_match: dict[str, Any] | None  # how the printed name was matched to the vendor table
    po_match: str | None  # printed, reread or fuzzy: how po_number was found
    candidates: list[dict[str, Any]]  # POs or vendors offered to the reviewer
    po_number: str | None  # set only while this doc holds the PO's claim
    reason: str | None  # why the last check failed; None while all pass
    detail: str | None
    decision: Literal["approved", "rejected"] | None
    decided_by: str | None
    hint_vendor_id: str | None  # vendor named in the page text before extraction; whose hints were loaded
    hints: dict[str, str]  # field -> the hint line the read prompt carried


class ReviewDecision(BaseModel):
    """What the reviewer sends to resume. `pick_po` is a correction of `po_number`."""

    action: Literal["approve", "reject", "correct", "pick_po"]
    reviewer: str
    field: Literal["po_number", "invoice_number", "vendor_name", "currency", "total_amount"] | None = None
    value: str | None = None

    @model_validator(mode="after")
    def needs_value(self) -> ReviewDecision:
        if self.action == "pick_po":
            self.field = "po_number"
        if self.action in ("correct", "pick_po") and (self.field is None or not self.value):
            raise ValueError(f"{self.action} needs a field and a value")
        return self


def fail(reason: Reason, detail: str | None = None, **update: Any) -> dict[str, Any]:
    return {"reason": reason.value, "detail": detail, **update}


def invoice_of(state: State) -> Invoice:
    return Invoice.model_validate(state["invoice"])


# Nodes


def extract(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    """The two model calls; skipped when the input already carries the read fields."""
    if state.get("raw") is not None:
        return {}
    document = load_document(state["path"])
    vendor = find_in_lines(runtime.context.vendor_index, document.pages[0].text.splitlines())
    hints = memory.served(runtime.store, vendor.vendor_id) if runtime.store and vendor else []
    update: dict[str, Any] = {
        "hint_vendor_id": vendor.vendor_id if vendor else None,
        "hints": {h.field: h.render() for h in hints},
    }
    try:
        raw, _, locations = read_and_locate(
            document=document, extractor=runtime.context.get_extractor(), hints=memory.prompt_notes(hints)
        )
    except (RefusedError, ValueError) as error:
        return update | {"raw": None, "locations": {}, "errors": [str(error)]}
    return update | {
        "scanned_pages": [p.number for p in document.pages if p.source is doc.Source.OCR],
        "raw": raw.model_dump(),
        "locations": {k: v.model_dump(mode="json") if v else None for k, v in locations.items()},
    }


def validate(state: State) -> dict[str, Any]:
    """Parse and validate; reruns after every correction, so it also clears the last failure."""
    if state.get("raw") is None:
        return fail(Reason.EXTRACTION_FAILED, "; ".join(state.get("errors", [])), invoice=None)
    invoice, errors = build_invoice(
        raw=RawFields.model_validate(state["raw"]),
        locations={k: Location.model_validate(v) if v else None for k, v in state["locations"].items()},
        verified=frozenset(state.get("verified", [])),
    )
    if invoice is None:
        return fail(Reason.EXTRACTION_FAILED, "; ".join(errors), invoice=None, errors=errors)
    return {"invoice": invoice.model_dump(mode="json"), "errors": [], "reason": None, "detail": None}


def identify_vendor(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    """Exact name first, then fuzzy; a close call between two vendors goes to a person."""
    name = invoice_of(state).vendor_name.value
    if vendor := runtime.context.purchasing.vendor_by_name(name):
        return {"vendor_id": vendor.vendor_id, "vendor_match": {"method": "exact"}, "candidates": []}
    best, ranked = identify(runtime.context.vendor_index, name)
    if best is None:
        return fail(
            Reason.UNKNOWN_VENDOR, f"{name!r} matches no vendor clearly", vendor_id=None,
            candidates=[c.model_dump() for c in ranked],
        )
    return {
        "vendor_id": best.vendor_id,
        "vendor_match": {"method": "fuzzy", "name": best.name, "score": round(best.score, 3)},
        "candidates": [],
    }


def check_duplicate(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    invoice = invoice_of(state)
    original = runtime.context.purchasing.register_invoice(
        vendor_id=state["vendor_id"], invoice_number=invoice.invoice_number.value, doc_id=state["doc_id"]
    )
    if original:
        return fail(Reason.DUPLICATE, f"same vendor and invoice number as {original}")
    return {}


def match_po(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    """Claim the printed PO, then compare currency and amount; the claim survives review."""
    purchasing, invoice, doc_id = runtime.context.purchasing, invoice_of(state), state["doc_id"]
    vendor_id, tolerance = state["vendor_id"], purchasing.tolerance()
    po, how = None, None
    if invoice.po_number:
        po, how = purchasing.purchase_order(invoice.po_number.value), "printed"
        if po is None and (reread := reread_po(state=state, invoice=invoice)):
            po, how = purchasing.purchase_order(reread), "reread"
        if po is None:
            po, how = fuzzy_po(invoice, purchasing.open_pos(vendor_id, doc_id), tolerance), "fuzzy"
    if reason := check_po(invoice=invoice, vendor_id=vendor_id, po=po):
        purchasing.release_claims(doc_id)
        found = candidates(invoice, purchasing.open_pos(vendor_id, doc_id), tolerance)
        return fail(reason, po.po_number if po else None, po_number=None, po_match=None, candidates=found)
    assert po is not None
    update = {"po_number": po.po_number, "po_match": how, "candidates": []}
    if (holder := purchasing.claim_po(po_number=po.po_number, doc_id=doc_id)) != doc_id:
        return fail(Reason.PO_TAKEN, f"{po.po_number} is claimed by {holder}", **update | {"po_number": None})
    if reason := check_amount(invoice=invoice, po=po, tolerance=tolerance):
        detail = f"invoice {invoice.total_amount.value} {invoice.currency.value}, PO {po.amount} {po.currency}"
        return fail(reason, detail, **update)
    if low := low_confidence_fields(invoice):
        return fail(Reason.LOW_CONFIDENCE, ", ".join(low), **update)
    return update


def reread_po(state: State, invoice: Invoice) -> str | None:
    """The PO number OCRed again from its box, when it was printed on a scanned page."""
    field = invoice.po_number
    if field is None or field.page not in state.get("scanned_pages", []) or field.bbox is None:
        return None
    po = canonical_po(doc.reread_region(state["path"], field.page, field.bbox))
    return po if po and po != field.value else None


def review(state: State, runtime: Runtime[Context]) -> Command[Literal["approve", "reject", "validate", "review"]]:
    """Pause for a reviewer. Runs again from the top on resume, so nothing before `interrupt` writes."""
    answer = interrupt(review_request(state=state, purchasing=runtime.context.purchasing))
    try:
        decision = ReviewDecision.model_validate(answer)
    except ValidationError as error:
        return Command(goto="review", update={"detail": f"invalid review answer: {error.errors()[0]['msg']}"})
    if decision.action == "approve":
        return Command(goto="approve", update={"decided_by": decision.reviewer})
    if decision.action == "reject":
        return Command(goto="reject", update={"decided_by": decision.reviewer})

    assert decision.field and decision.value
    raw = dict(state.get("raw") or dict.fromkeys(RawFields.model_fields))
    runtime.context.purchasing.log_correction(
        doc_id=state["doc_id"], field=decision.field, old=raw.get(decision.field), new=decision.value,
        reviewer=decision.reviewer,
    )
    if runtime.store:
        learn(state=state, store=runtime.store, decision=decision, wrong=raw.get(decision.field))
    raw[decision.field] = decision.value
    verified = sorted({*state.get("verified", []), decision.field})
    locations = state.get("locations") or {}
    return Command(goto="validate", update={"raw": raw, "verified": verified, "locations": locations})


def learn(state: State, store: BaseStore, decision: ReviewDecision, wrong: str | None) -> None:
    """The correction as a memory observation. Runs after `interrupt` returned, so once per answer."""
    vendor_id = state.get("vendor_id") or state.get("hint_vendor_id")
    if vendor_id is None or not Path(state["path"]).is_file():
        return
    assert decision.field and decision.value
    memory.observe(
        store, vendor_id=vendor_id, document=load_document(state["path"]), doc_id=state["doc_id"],
        field=decision.field, wrong=wrong, corrected=decision.value, reviewer=decision.reviewer,
    )


def approve(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    decided_by = state.get("decided_by") or "agent"
    hinted = set(state.get("hints") or {}) - set(state.get("verified", []))
    if runtime.store and hinted and state.get("vendor_id") == state.get("hint_vendor_id"):
        memory.confirm(runtime.store, vendor_id=state["vendor_id"], fields=hinted, doc_id=state["doc_id"])
    runtime.context.purchasing.record_decision(
        doc_id=state["doc_id"], decision="approved", po_number=state.get("po_number"),
        reason=state.get("reason"), decided_by=decided_by,
    )
    return {"decision": "approved", "decided_by": decided_by}


def reject(state: State, runtime: Runtime[Context]) -> dict[str, Any]:
    purchasing = runtime.context.purchasing
    purchasing.release_claims(state["doc_id"])
    purchasing.record_decision(
        doc_id=state["doc_id"], decision="rejected", po_number=None, reason=state.get("reason"),
        decided_by=state["decided_by"] or "unknown",
    )
    return {"decision": "rejected", "po_number": None}


def review_request(state: State, purchasing: Purchasing) -> dict[str, Any]:
    """What the reviewer sees: why the agent stopped, each field with its page region, and the PO."""
    po_number = state.get("po_number") or (
        (state.get("invoice") or {}).get("po_number") or {}
    ).get("value")
    po = purchasing.purchase_order(po_number) if po_number else None
    return {
        "doc_id": state["doc_id"],
        "reason": state.get("reason"),
        "detail": state.get("detail"),
        "fields": state.get("invoice") or state.get("raw"),
        "vendor_id": state.get("vendor_id"),
        "purchase_order": po.model_dump(mode="json") if po else None,
        "po_match": state.get("po_match"),
        "vendor_match": state.get("vendor_match"),
        "candidates": state.get("candidates", []),
        "hints": state.get("hints", {}),
        "actions": ["approve", "reject", "correct", "pick_po"],
    }


# Graph


def next_or_review(next_node: str):
    def route(state: State) -> str:
        return "review" if state.get("reason") else next_node

    route.__name__ = f"to_{next_node}"
    return route


def build(checkpointer: Any = None, store: BaseStore | None = None):
    builder = StateGraph(State, context_schema=Context)
    builder.add_node("extract", extract)
    builder.add_node("validate", validate)
    builder.add_node("identify_vendor", identify_vendor)
    builder.add_node("check_duplicate", check_duplicate)
    builder.add_node("match_po", match_po)
    builder.add_node("review", review)
    builder.add_node("approve", approve)
    builder.add_node("reject", reject)

    builder.add_edge(START, "extract")
    builder.add_edge("extract", "validate")
    for node, nxt in [
        ("validate", "identify_vendor"),
        ("identify_vendor", "check_duplicate"),
        ("check_duplicate", "match_po"),
        ("match_po", "approve"),
    ]:
        builder.add_conditional_edges(node, next_or_review(nxt), [nxt, "review"])
    builder.add_edge("approve", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer, store=store)


def start(doc_id: str, path: str | Path) -> State:
    return {
        "doc_id": doc_id, "path": str(path), "verified": [], "scanned_pages": [], "candidates": [],
        "reason": None, "decided_by": None,
    }


graph = build()  # for LangGraph Studio, which brings its own checkpointer and store
