"""Gradio demo: extract an invoice, match it against the POs, review it, browse eval runs.

    uv run --group demo --env-file .env python -m demo.app

Extract calls Claude twice per invoice (cached per file). Match & review runs the graph on the
working DB; "fields from labels" makes no API calls.
"""

from __future__ import annotations

import json
import uuid
from functools import cache
from pathlib import Path
from typing import Any

import gradio as gr
import pymupdf
from langgraph.types import Command
from PIL import Image

from evals.extraction import matches, report
from evals.matching import from_labels
from invoice_agent import config
from invoice_agent.agent import (
    InvoiceState,
    InvoiceWorkflow,
    ReviewAction,
    memory_checkpointer,
    new_invoice,
)
from invoice_agent.agent.state import POMatchMethod
from invoice_agent.domain.invoice import INVOICE_FIELDS, Invoice
from invoice_agent.purchasing.po_matching import MIN_CONFIDENCE
from invoice_agent.reading.llm import ClaudeFieldReader
from invoice_agent.reading.reader import ExtractionResult, InvoiceReader

DATA = Path("data/synthetic")
RUNS = Path("data/runs")
VIEW_DPI = 110
SOURCES = ["fields from labels (no API calls)", "extract with Claude"]

Box = tuple[float, float, float, float]
Annotated = tuple[Image.Image, list[tuple[tuple[int, int, int, int], str]]]


def load_records() -> dict[str, dict[str, Any]]:
    """Labelled invoices keyed by dropdown label, e.g. "003_masthead_0001 · scanned · dev"."""
    path = DATA / "labels.jsonl"
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {f"{r['doc_id']} · {r['kind']} · {r['split']}": r for r in records}


RECORDS = load_records()


def render_pages(path: Path, boxes: list[tuple[int, Box, str]]) -> Annotated:
    """All pages stacked into one image; `boxes` are (page, box in PDF points, label)."""
    scale = VIEW_DPI / 72
    images, offsets, top = [], [], 0
    with pymupdf.open(path) as pdf:
        for page in pdf:
            pixmap = page.get_pixmap(dpi=VIEW_DPI)
            images.append(Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples))
            offsets.append(top)
            top += pixmap.height
    sheet = Image.new("RGB", (max(i.width for i in images), top), "white")
    for image, offset in zip(images, offsets, strict=True):
        sheet.paste(image, (0, offset))
    scaled = []
    for page, (x0, y0, x1, y1), label in boxes:
        dy = offsets[page - 1]
        scaled.append(
            (
                (
                    round(x0 * scale),
                    round(y0 * scale) + dy,
                    round(x1 * scale),
                    round(y1 * scale) + dy,
                ),
                label,
            )
        )
    return sheet, scaled


def invoice_boxes(invoice: Invoice | None) -> list[tuple[int, Box, str]]:
    """Each read field's box, page and label, for drawing on the page image."""
    if invoice is None:
        return []
    boxes = []
    for name in INVOICE_FIELDS:
        field = getattr(invoice, name)
        if field is not None and field.page and field.bbox:
            boxes.append((field.page, field.bbox, f"{name} {field.confidence:.2f}"))
    return boxes


class ExtractTab:
    """Read, locate and validate one PDF; show each field's box and confidence."""

    HEADERS = (
        "field",
        "read",
        "value",
        "located",
        "words match",
        "confidence",
        "status",
    )

    def build(self) -> None:
        """Lay out the tab."""
        with gr.Row():
            choice = gr.Dropdown(choices=list(RECORDS), label="Synthetic invoice", scale=3)
            upload = gr.File(label="…or upload a PDF", file_types=[".pdf"], type="filepath", scale=2)
        run = gr.Button("Extract", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            image = gr.AnnotatedImage(label="Located fields", scale=3)
            table = gr.Dataframe(label="Fields", scale=2, wrap=True)
        run.click(fn=self.run, inputs=[choice, upload], outputs=[image, table, status])

    def run(self, choice: str | None, upload: str | None) -> tuple[Annotated, Any, str]:
        """Read the chosen or uploaded PDF and show fields, boxes and errors."""
        record = None
        if upload:
            path = upload
        elif choice:
            record = RECORDS[choice]
            path = str(DATA / record["file"])
        else:
            raise gr.Error("Pick an invoice or upload a PDF.")
        result = _extract(path)
        headers = [*self.HEADERS, *(["vs label"] if record else [])]
        table = gr.Dataframe(value=self._rows(result, record), headers=headers)
        return (
            render_pages(Path(path), invoice_boxes(result.invoice)),
            table,
            self._verdict(result),
        )

    @staticmethod
    def _rows(result: ExtractionResult, record: dict[str, Any] | None) -> list[list[Any]]:
        raw = result.extraction.raw.model_dump()
        rows = []
        for name in INVOICE_FIELDS:
            location = result.extraction.locations.get(name)
            field = getattr(result.invoice, name) if result.invoice else None
            confidence = field.confidence if field else None
            row = [
                name,
                raw[name],
                str(field.value) if field else None,
                location.method.value if location else "not found",
                location.matches if location else None,
                round(confidence, 2) if confidence is not None else None,
                "review" if confidence is None or confidence < MIN_CONFIDENCE else "ok",
            ]
            if record is not None:
                label = record["fields"].get(name) or {}
                expected = label.get("value") if label.get("text") else None
                row.append("✓" if matches(name, raw[name], expected) else f"✗ expected {expected}")
            rows.append(row)
        return rows

    @staticmethod
    def _verdict(result: ExtractionResult) -> str:
        if result.invoice is None:
            return "### ❌ Not a valid invoice\n" + "\n".join(f"- {e}" for e in result.errors)
        flagged = [
            name
            for name in INVOICE_FIELDS
            if (field := getattr(result.invoice, name)) is not None and field.confidence < MIN_CONFIDENCE
        ]
        return f"### ⚠️ Needs review: {', '.join(flagged)}" if flagged else "### ✅ All fields confident"


@cache
def _extract(path: str) -> ExtractionResult:
    return InvoiceReader(ClaudeFieldReader()).extract(path)


class ReviewTab:
    """Run the graph on one invoice; when it pauses, answer as the reviewer."""

    def __init__(self) -> None:
        self._open()

    def _open(self) -> None:
        self.workflow = InvoiceWorkflow.create()
        self.graph = self.workflow.compile(checkpointer=memory_checkpointer())

    def build(self) -> None:
        """Lay out the tab."""
        with gr.Row():
            choice = gr.Dropdown(choices=list(RECORDS), label="Synthetic invoice", scale=3)
            source = gr.Radio(SOURCES, value=SOURCES[0], label="Fields", scale=2)
        with gr.Row():
            run = gr.Button("Run", variant="primary")
            reset = gr.Button("Reset database")
        outcome = gr.Markdown()
        with gr.Group(visible=False) as review_box:
            with gr.Row():
                action = gr.Radio([a.value for a in ReviewAction], value="approve", label="Decision")
                field = gr.Dropdown(list(INVOICE_FIELDS), label="Field (correct)")
                value = gr.Textbox(label="Value (correct / pick_po)")
                reviewer = gr.Textbox(value="demo", label="Reviewer")
            send = gr.Button("Submit review", variant="primary")
        with gr.Row():
            image = gr.AnnotatedImage(label="Fields on the page", scale=3)
            with gr.Column(scale=2):
                fields = gr.Dataframe(label="Invoice", wrap=True)
                po = gr.Dataframe(label="Purchase order")
        thread, record = gr.State(), gr.State()
        outputs = [outcome, fields, po, image, thread, record, review_box]
        run.click(fn=self.run, inputs=[choice, source], outputs=outputs)
        send.click(
            fn=self.answer,
            inputs=[thread, record, action, field, value, reviewer],
            outputs=outputs,
        )
        reset.click(fn=self.reset, outputs=outcome)

    def run(self, choice: str | None, source: str) -> tuple[Any, ...]:
        """Start the graph on one invoice; show the decision or the review request."""
        if not choice:
            raise gr.Error("Pick an invoice.")
        record = RECORDS[choice]
        if source == SOURCES[0]:
            state = from_labels(record, DATA)
        else:
            state = new_invoice(record["doc_id"], DATA / record["file"])
        # New thread per run: rerunning an invoice starts over instead of resuming.
        config = {"configurable": {"thread_id": f"{record['doc_id']}-{uuid.uuid4().hex[:8]}"}}
        return self._show(self.graph.invoke(state, config, version="v2"), config, record)

    def answer(
        self,
        config: dict | None,
        record: dict | None,
        action: str,
        field: str | None,
        value: str,
        reviewer: str,
    ) -> tuple[Any, ...]:
        """Resume the paused graph with the reviewer's answer."""
        if not config or not record:
            raise gr.Error("Run an invoice first.")
        reply = {
            "action": action,
            "reviewer": reviewer or "demo",
            "field": field,
            "value": value or None,
        }
        return self._show(
            self.graph.invoke(Command(resume=reply), config, version="v2"),
            config,
            record,
        )

    def reset(self) -> str:
        """Throw away the working DB and every thread: start from the frozen set again."""
        config.DB.unlink(missing_ok=True)
        self._open()
        return "Working database reset to the frozen copy."

    def _show(self, output: Any, config: dict, record: dict) -> tuple[Any, ...]:
        state: InvoiceState = output.value
        expected = record["expected"]
        label = f"\n\nLabel: **{expected['decision']}** {expected['reason'] or expected['po_number'] or ''}"
        if output.interrupts:
            request = output.interrupts[0].value
            head, po = self._paused(request), request.get("purchase_order")
        else:
            head = self._decided(state)
            po = self.workflow.db.purchase_order(state.po_number).model_dump(mode="json") if state.po_number else None
        field_headers = ["field", "printed", "value", "confidence", "reviewer typed"]
        return (
            head + label,
            gr.Dataframe(value=self._field_rows(state), headers=field_headers),
            gr.Dataframe(
                value=[[k, str(v)] for k, v in (po or {}).items()],
                headers=["purchase order", ""],
            ),
            render_pages(DATA / record["file"], invoice_boxes(state.invoice)),
            config,
            record,
            gr.update(visible=bool(output.interrupts)),
        )

    @staticmethod
    def _paused(request: dict[str, Any]) -> str:
        head = f"### ⏸ Waiting for review: `{request['reason']}`\n{request.get('detail') or ''}"
        options = [
            f"`{c['po_number']}` {c['amount']}" + (" (within tolerance)" if c["within_tolerance"] else "")
            for c in request["po_candidates"]
        ] + [f"`{c['vendor_id']}` {c['name']}" for c in request["vendor_candidates"]]
        return head + ("\n\nCandidates: " + ", ".join(options) if options else "")

    @staticmethod
    def _decided(state: InvoiceState) -> str:
        head = f"### {'✅ Approved' if state.decision == 'approved' else '🚫 Rejected'} by {state.decided_by}"
        if state.po_number:
            head += f" against {state.po_number}"
        if state.po_match not in (None, POMatchMethod.PRINTED) and state.invoice and state.invoice.po_number:
            head += f"\n\nPO found by **{state.po_match.value}** match: printed {state.invoice.po_number.text!r}"
        if state.vendor_match and state.vendor_match.method == "fuzzy":
            head += f"\n\nVendor matched to **{state.vendor_match.name}** (score {state.vendor_match.score})"
        return head

    @staticmethod
    def _field_rows(state: InvoiceState) -> list[list[Any]]:
        if state.invoice is None:
            raw = state.extraction.raw.model_dump() if state.extraction else {}
            return [[name, raw.get(name), None, None, False] for name in INVOICE_FIELDS]
        rows = []
        for name in INVOICE_FIELDS:
            field = getattr(state.invoice, name)
            rows.append(
                [
                    name,
                    field.text if field else None,
                    str(field.value) if field else None,
                    round(field.confidence, 2) if field else None,
                    name in state.verified,
                ]
            )
        return rows


class RunsTab:
    """Accuracy of past extraction eval runs."""

    def build(self, app: gr.Blocks) -> None:
        """Lay out the tab."""
        files = self._files()
        choice = gr.Dropdown(choices=files, label="Run", value=next(iter(files), None))
        summary = gr.Markdown()
        invoices = gr.Dataframe(
            headers=["doc_id", "kind", "valid", "misread", "not located"],
            label="Invoices",
        )
        choice.change(fn=self.show, inputs=choice, outputs=[summary, invoices])
        app.load(fn=self.show, inputs=choice, outputs=[summary, invoices])

    @staticmethod
    def _files() -> list[str]:
        return sorted((p.name for p in RUNS.glob("extraction_*.jsonl")), reverse=True) if RUNS.exists() else []

    @staticmethod
    def show(name: str | None) -> tuple[str, list[list[Any]]]:
        """One run file as its summary and rows."""
        if not name:
            return "", []
        rows = [json.loads(line) for line in (RUNS / name).open(encoding="utf-8")]
        table = [
            [
                r["doc_id"],
                r["kind"],
                r["valid"],
                ", ".join(f for f, v in r["fields"].items() if not v["correct"]),
                ", ".join(f for f, v in r["fields"].items() if not v["located"]),
            ]
            for r in rows
        ]
        return f"```\n{report(rows)}\n```", table


def build() -> gr.Blocks:
    """The whole app."""
    with gr.Blocks(title="Invoice agent demo") as app:
        gr.Markdown("# Invoice agent\nRead the invoice, match it to a PO, ask a person only when something is off.")
        with gr.Tab("Extract"):
            ExtractTab().build()
        with gr.Tab("Match & review"):
            ReviewTab().build()
        with gr.Tab("Eval runs"):
            RunsTab().build(app)
    return app


if __name__ == "__main__":
    build().launch()
