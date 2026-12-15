"""Vendor memory on vs off: the same invoices, the same simulated reviewer, with and without a store.

    uv run python -m evals.memory                                  # scripted reader: no API calls
    uv run --env-file .env python -m evals.memory --source extract --split dev --modes on   # Claude

Each vendor's invoices run in date order and the label reviewer answers every interrupt, so its
corrections teach memory as they would in production. The first --learn invoices of each vendor are
not scored: a hint needs memory.PROMOTE_AFTER corrections before it can help. An invoice's own
correction comes after its read, so nothing it teaches reaches its own score.

The scripted reader returns the labels but makes one vendor-specific mistake, the kind a layout
invites: the vendor's own order number for the PO when one is printed, else the subtotal for the
total. It reads right only when the hints point at the label printed next to the right value.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from evals import reviewer
from invoice_agent.agent import (
    InvoiceWorkflow,
    memory_checkpointer,
    new_invoice,
    workflow,
)
from invoice_agent.domain.invoice import INVOICE_FIELDS as FIELDS
from invoice_agent.memory.vendor_memory import (
    PROMOTE_AFTER,
    VendorMemory,
    label_key,
    label_next_to,
)
from invoice_agent.reading.document import Box, Document, load_document
from invoice_agent.reading.llm import (
    Citation,
    Citations,
    ClaudeFieldReader,
    FieldReader,
    NumberedWords,
    RawFields,
)

MAX_ANSWERS = 6  # a reviewer that keeps getting asked is a bug, not a slow invoice
HINT_LINE = re.compile(r'^- (\w+): the value printed next to "([^"]*)"', re.MULTILINE)  # Hint.render


def trap(record: dict[str, Any]) -> tuple[str, str] | None:
    """The field the scripted reader gets wrong on this vendor's invoices, and the label it reads instead."""
    fields = record["fields"]
    if "po_number" in fields and "vendor_order_ref" in fields:
        return "po_number", "vendor_order_ref"
    if "total_amount" in fields and "subtotal" in fields:
        return "total_amount", "subtotal"
    return None


class ScriptedReader:
    """Reads the labels, with the vendor's trap unless a hint names the right value's label."""

    def __init__(self, records: list[dict[str, Any]], data: Path) -> None:
        self.records = {str(data / r["file"]): r for r in records}
        self.sources: dict[str, dict[str, str]] = {}  # path -> field -> label it was read from

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        """Label values, with the trap's value unless a hint points away from it."""
        record = self.records[str(document.path)]
        sources = {f: f for f in FIELDS if f in record["fields"]}
        if (mistake := trap(record)) and not self.follows(document, record, mistake[0], hints):
            sources[mistake[0]] = mistake[1]
        self.sources[str(document.path)] = sources
        return RawFields(**dict.fromkeys(FIELDS) | {f: record["fields"][s]["text"] for f, s in sources.items()})

    def follows(self, document: Document, record: dict[str, Any], field: str, hints: str | None) -> bool:
        """Whether `hints` name the label printed next to the right value."""
        label = record["fields"][field]
        anchor = label_next_to(document.pages[label["page"] - 1], label["bbox"])
        hinted = {f: label_key(a) for f, a in HINT_LINE.findall(hints or "")}
        return anchor is not None and hinted.get(field) == label_key(anchor)

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        """Cites the words inside each source label's box, as a locate call that gets it right."""
        record = self.records[str(document.path)]
        citations = []
        for field, source in self.sources[str(document.path)].items():
            label = record["fields"][source]
            x0, y0, x1, y1 = label["bbox"]
            ids = [
                n
                for n, (page, i) in numbered.words.items()
                if page == label["page"] and inside(document.pages[page - 1].words[i].bbox, (x0, y0, x1, y1))
            ]
            citations.append(Citation(field=field, word_ids=ids))  # type: ignore[arg-type]
        return Citations(citations=citations)


def inside(box: Box, outer: Box, pad: float = 1.0) -> bool:
    """Whether the centre of `box` is inside `outer`."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] - pad <= cx <= outer[2] + pad and outer[1] - pad <= cy <= outer[3] + pad


class Recording:
    """Keeps each first read, before any correction overwrites it in the graph state."""

    def __init__(self, inner: FieldReader) -> None:
        self.inner = inner
        self.reads: dict[str, tuple[RawFields, str | None]] = {}

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        """Pass through, keeping the first read per document."""
        raw = self.inner.read(document, hints=hints)
        self.reads[str(document.path)] = (raw, hints)
        return raw

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        """Pass through."""
        return self.inner.locate(document, fields, numbered)


def run(
    records: list[dict[str, Any]],
    data: Path,
    reader: Recording,
    use_memory: bool,
    learn: int,
) -> list[dict]:
    """Every record through the graph on a fresh copy of the database and an empty store."""
    store = InMemoryStore() if use_memory else None
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "purchasing.sqlite"
        shutil.copy(data / "purchasing.sqlite", db)
        graph = InvoiceWorkflow.create(db, field_reader=reader).compile(memory_checkpointer(), store=store)
        position: dict[str, int] = defaultdict(int)
        for record in records:
            config = {
                "configurable": {"thread_id": record["doc_id"]},
                "run_name": f"invoice {record['doc_id']}",
                "metadata": {"eval": "memory", "memory": use_memory},
            }
            out = graph.invoke(
                new_invoice(record["doc_id"], data / record["file"]),
                config,
                version="v2",
            )
            first = out.interrupts[0].value["reason"] if out.interrupts else None
            answers = []
            while out.interrupts and len(answers) < MAX_ANSWERS:
                answers.append(reviewer.answer(record, out.interrupts[0].value))
                out = graph.invoke(Command(resume=answers[-1]), config, version="v2")
            raw, hints = reader.reads[str(data / record["file"])]
            rows.append(
                score(
                    record,
                    raw,
                    hints,
                    first,
                    answers,
                    out,
                    scored=position[record["vendor_id"]] >= learn,
                )
            )
            position[record["vendor_id"]] += 1
            row = rows[-1]
            print(
                f"  {row['doc_id']}: misread {row['misread'] or '-'}, hints {row['hints'] or '-'}, "
                f"{row['first'] or 'approved'} -> {row['final']} after {len(answers)} answers"
            )
    if store:
        for vendor_id in sorted({r["vendor_id"] for r in records}):
            for hint in VendorMemory(store).hints(vendor_id):
                print(
                    f"  {vendor_id} {hint.key:<32} {'served' if hint.served else 'not served':<10} confidence {hint.confidence:.2f}, "
                    f"{len(hint.observations)} corrections, {len(hint.confirmations)} confirmations"
                )
    return rows


def score(
    record: dict[str, Any],
    raw: RawFields,
    hints: str | None,
    first: str | None,
    answers: list[dict],
    out: Any,
    scored: bool,
) -> dict[str, Any]:
    """One run-file row: first read, decisions and corrections for one invoice."""
    expected = record["expected"]
    final = "review" if out.interrupts else out.value.decision
    approved = final == "approved"
    first_right = first is None if expected["decision"] == "auto_approve" else first == expected["reason"]
    return {
        "doc_id": record["doc_id"],
        "vendor_id": record["vendor_id"],
        "scored": scored,
        "hints": hints,
        "misread": reviewer.misread(record, raw.model_dump()),
        "first": first,
        "first_correct": first_right,
        "corrections": sum(a["action"] in ("correct", "pick_po") for a in answers),
        "final": final,
        "final_correct": approved == (expected["decision"] == "auto_approve")
        and (not approved or out.value.po_number == expected["po_number"]),
        "wrong_approval": first is None
        and (expected["decision"] != "auto_approve" or out.value.po_number != expected["po_number"]),
    }


def report(by_mode: dict[str, list[dict[str, Any]]]) -> str:
    """Memory off vs on, side by side."""

    def stats(rows: list[dict[str, Any]]) -> list[str]:
        n = len(rows) or 1
        fields = len(FIELDS) * len(rows) or 1
        right = fields - sum(len(r["misread"]) for r in rows)
        return [
            str(len(rows)),
            f"{right / fields:.1%}",
            f"{sum(not r['misread'] for r in rows) / n:.1%}",
            f"{sum(r['first'] is not None for r in rows) / n:.1%}",
            f"{sum(r['first_correct'] for r in rows) / n:.1%}",
            str(sum(r["corrections"] for r in rows)),
            f"{sum(r['final_correct'] for r in rows) / n:.1%}",
            str(sum(r["wrong_approval"] for r in rows)),
        ]

    names = [
        "scored invoices",
        "field accuracy (first read)",
        "invoices read clean",
        "escalation rate",
        "agent decision accuracy",
        "reviewer corrections",
        "final decision accuracy",
        "wrong auto-approvals",
    ]
    columns = {mode: stats([r for r in rows if r["scored"]]) for mode, rows in by_mode.items()}
    lines = [f"{'':<30}" + "".join(f"{'memory ' + m:>14}" for m in columns)]
    for i, name in enumerate(names):
        lines.append(f"{name:<30}" + "".join(f"{c[i]:>14}" for c in columns.values()))
    return "\n".join(lines)


def main() -> None:
    """Run every invoice with memory off, then on, in the same order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="all")
    parser.add_argument("--source", choices=["scripted", "extract"], default="scripted")
    parser.add_argument("--modes", default="off,on", help="comma-separated: off, on")
    parser.add_argument(
        "--learn",
        type=int,
        default=PROMOTE_AFTER,
        help="leading invoices per vendor not scored",
    )
    parser.add_argument("--out", type=Path, default=Path("data/runs"))
    args = parser.parse_args()

    records = [json.loads(line) for line in (args.data / "labels.jsonl").open(encoding="utf-8")]
    records = [r for r in records if args.split in ("all", r["split"])]
    records.sort(key=lambda r: (r["vendor_id"], r["seq"], r["doc_id"]))
    workflow._load = cache(load_document)  # both modes read the same PDFs; OCR them once

    by_mode = {}
    for mode in args.modes.split(","):
        inner = ScriptedReader(records, args.data) if args.source == "scripted" else ClaudeFieldReader()
        print(f"memory {mode}")
        by_mode[mode] = run(
            records,
            args.data,
            Recording(inner),
            use_memory=mode == "on",
            learn=args.learn,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"memory_{args.split}_{args.source}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.write_text(
        "".join(json.dumps({"memory": m, **r}) + "\n" for m, rows in by_mode.items() for r in rows),
        encoding="utf-8",
    )
    print()
    print(report(by_mode))
    print(f"-> {out}")
    wait_for_all_tracers()


if __name__ == "__main__":
    main()
