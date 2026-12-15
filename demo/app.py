"""Demo dashboard: run the extractor on an invoice and see each field's value, box and confidence.

    uv run --group demo --env-file .env python -m demo.app

The Extract tab calls the Claude API twice per invoice; results are cached for the session.
The Eval runs tab only reads files written by `evals.extraction`.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import gradio as gr
import pymupdf
from PIL import Image

from evals.extraction import FIELDS, matches, report
from invoice_agent.extract import ClaudeExtractor
from invoice_agent.pipeline import Result, extract_invoice

DATA = Path("data/synthetic")
RUNS = Path("data/runs")
VIEW_DPI = 110
REVIEW_BELOW = 0.5  # same bar as field_confidence: lower goes to a person


def synthetic_records() -> dict[str, dict[str, Any]]:
    """Labelled invoices by dropdown label, e.g. "003_masthead_0001 · scanned · dev"."""
    path = DATA / "labels.jsonl"
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {f"{r['doc_id']} · {r['kind']} · {r['split']}": r for r in records}


RECORDS = synthetic_records()


@cache
def run_extraction(path: str) -> Result:
    """Cached per file, so switching back to an invoice does not call the API again."""
    return extract_invoice(path=path, extractor=ClaudeExtractor())


def annotated_pages(result: Result) -> tuple[Image.Image, list[tuple[tuple[int, int, int, int], str]]]:
    """All pages stacked into one image, with a box per located field labelled by name and confidence."""
    scale = VIEW_DPI / 72
    images, offsets, top = [], [], 0
    with pymupdf.open(result.document.path) as pdf:
        for page in pdf:
            pixmap = page.get_pixmap(dpi=VIEW_DPI)
            images.append(Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples))
            offsets.append(top)
            top += pixmap.height
    sheet = Image.new("RGB", (max(i.width for i in images), top), "white")
    for image, offset in zip(images, offsets, strict=True):
        sheet.paste(image, (0, offset))

    boxes = []
    for name, location in result.locations.items():
        if location is None:
            continue
        x0, y0, x1, y1 = (round(v * scale) for v in location.bbox)
        offset = offsets[location.page - 1]
        confidence = field_confidence_of(result=result, name=name)
        boxes.append(((x0, y0 + offset, x1, y1 + offset), f"{name} {confidence:.2f}"))
    return sheet, boxes


def field_confidence_of(result: Result, name: str) -> float:
    """The confidence the pipeline gave the field; 0 when the invoice did not validate."""
    if result.invoice is None:
        return 0.0
    field = getattr(result.invoice, name)
    return field.confidence if field is not None else 0.0


def fields_table(result: Result, record: dict[str, Any] | None) -> list[list[Any]]:
    """One row per field: what was read, how it was located, its confidence and, for labelled
    invoices, whether the read value is right."""
    raw = result.raw.model_dump()
    rows = []
    for name in FIELDS:
        location = result.locations.get(name)
        invoice_field = getattr(result.invoice, name) if result.invoice else None
        confidence = invoice_field.confidence if invoice_field else None
        row = [
            name,
            raw[name],
            str(invoice_field.value) if invoice_field else None,
            location.method.value if location else "not found",
            location.matches if location else None,
            round(confidence, 2) if confidence is not None else None,
            "review" if confidence is None or confidence < REVIEW_BELOW else "ok",
        ]
        if record is not None:
            label = record["fields"].get(name) or {}
            expected = label.get("value") if label.get("text") else None
            row.append("✓" if matches(field=name, predicted=raw[name], expected=expected) else f"✗ expected {expected}")
        rows.append(row)
    return rows


def verdict(result: Result) -> str:
    if result.invoice is None:
        return "### ❌ Not a valid invoice\n" + "\n".join(f"- {e}" for e in result.errors)
    flagged = [
        name
        for name in FIELDS
        if (field := getattr(result.invoice, name)) is not None and field.confidence < REVIEW_BELOW
    ]
    if flagged:
        return f"### ⚠️ Needs review: {', '.join(flagged)}"
    return "### ✅ All fields confident"


def extract(choice: str | None, upload: str | None) -> tuple[Any, ...]:
    """Run on the uploaded PDF if there is one, else on the chosen synthetic invoice."""
    record = None
    if upload:
        path = upload
    elif choice:
        record = RECORDS[choice]
        path = str(DATA / record["file"])
    else:
        raise gr.Error("Pick an invoice or upload a PDF.")
    result = run_extraction(path)
    headers = ["field", "read", "value", "located", "words match", "confidence", "status"]
    if record is not None:
        headers.append("vs label")
    table = gr.Dataframe(value=fields_table(result=result, record=record), headers=headers)
    return annotated_pages(result), table, verdict(result)


def run_files() -> list[str]:
    return sorted((p.name for p in RUNS.glob("extraction_*.jsonl")), reverse=True) if RUNS.exists() else []


def show_run(name: str | None) -> tuple[str, list[list[Any]]]:
    """The run's accuracy table, and one row per invoice with its misses."""
    if not name:
        return "", []
    rows = [json.loads(line) for line in (RUNS / name).open(encoding="utf-8")]
    per_invoice = []
    for row in rows:
        wrong = [f for f, v in row["fields"].items() if not v["correct"]]
        unlocated = [f for f, v in row["fields"].items() if not v["located"]]
        per_invoice.append([row["doc_id"], row["kind"], row["valid"], ", ".join(wrong), ", ".join(unlocated)])
    return f"```\n{report(rows)}\n```", per_invoice


def build() -> gr.Blocks:
    with gr.Blocks(title="Invoice extraction demo") as app:
        gr.Markdown("# Invoice extraction\nRead → locate → validate. Boxes show where each field was found.")
        with gr.Tab("Extract"):
            with gr.Row():
                choice = gr.Dropdown(choices=list(RECORDS), label="Synthetic invoice", scale=3)
                upload = gr.File(label="…or upload a PDF", file_types=[".pdf"], type="filepath", scale=2)
            run = gr.Button("Extract", variant="primary")
            status = gr.Markdown()
            with gr.Row():
                image = gr.AnnotatedImage(label="Located fields", scale=3)
                table = gr.Dataframe(label="Fields", scale=2, wrap=True)
            run.click(fn=extract, inputs=[choice, upload], outputs=[image, table, status])

        with gr.Tab("Eval runs"):
            run_choice = gr.Dropdown(choices=run_files(), label="Run", value=next(iter(run_files()), None))
            summary = gr.Markdown()
            invoices = gr.Dataframe(headers=["doc_id", "kind", "valid", "misread", "not located"], label="Invoices")
            run_choice.change(fn=show_run, inputs=run_choice, outputs=[summary, invoices])
            app.load(fn=show_run, inputs=run_choice, outputs=[summary, invoices])
    return app


if __name__ == "__main__":
    build().launch()
