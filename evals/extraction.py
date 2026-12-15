"""Field-level extraction accuracy on the synthetic set, split by digital vs scanned.

    uv run python -m evals.extraction --split dev                      # two Claude calls per invoice, released prompts
    uv run python -m evals.extraction --split dev --prompt-version v1
    uv run python -m evals.extraction --split dev --plain              # baseline: one call on the PDF, nothing else

A field is correct when the extracted text normalizes to the labelled value; it is located when its
box is in the labelled place on the right page (see `same_place`). Per-invoice results go to --out, with
the prompt version, tokens and wall time of every call (see `evals.runs`).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import tracing_context

from evals.runs import invoice_cost
from invoice_agent.domain.invoice import (
    INVOICE_FIELDS,
    Box,
    canonical_po,
    normalize_vendor,
)
from invoice_agent.domain.money import parse_amount, parse_currency
from invoice_agent.reading.llm import ClaudeFieldReader, RawFields
from invoice_agent.reading.locate import Location
from invoice_agent.reading.reader import InvoiceReader

FIELDS = INVOICE_FIELDS  # evals.reviewer and evals.memory import it under this name

NORMALIZE: dict[str, Callable[[str], Any]] = {
    "po_number": canonical_po,
    "invoice_number": str.strip,
    "vendor_name": normalize_vendor,
    "currency": parse_currency,
    "total_amount": parse_amount,
}


def matches(field: str, predicted: str | None, expected: Any) -> bool:
    """Whether the read text means the labelled value, after the field's normalization."""
    if predicted is None or expected is None:
        return predicted is None and expected is None
    try:
        got = NORMALIZE[field](predicted)
    except ValueError:
        return False
    if field == "po_number":
        expected = canonical_po(expected)  # labels keep look-alike letters as printed: "PO-785Z55"
    elif field == "vendor_name":
        expected = normalize_vendor(expected)
    elif field == "total_amount":
        expected = Decimal(expected)
    return got == expected


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    return overlap / (box_area(a) + box_area(b) - overlap)


def box_area(box: Box) -> float:
    """Area of a box, 0 if degenerate."""
    return (box[2] - box[0]) * (box[3] - box[1])


def same_place(predicted: Box, label: Box) -> bool:
    """IoU >= 0.5, or the predicted box's centre inside the label's: OCR boxes hug the ink, so a
    one-character value like "€" is boxed right but overlaps its font-height label box by less."""
    cx, cy = (predicted[0] + predicted[2]) / 2, (predicted[1] + predicted[3]) / 2
    return iou(predicted, label) >= 0.5 or (label[0] <= cx <= label[2] and label[1] <= cy <= label[3])


def score(
    record: dict[str, Any],
    raw: RawFields,
    locations: dict[str, Location | None],
    valid: bool | None,
    errors: list[str],
) -> dict[str, Any]:
    """One invoice's row: per field, whether it was read right and boxed in the right place.

    `valid` is None for the plain call, which builds no invoice.
    """
    read = raw.model_dump()
    fields = {}
    for field in FIELDS:
        label = record["fields"].get(field) or {
            "value": None,
            "bbox": None,
            "page": None,
        }
        expected = label["value"] if label.get("text") else None
        got = locations.get(field)
        fields[field] = {
            "expected": str(expected) if expected is not None else None,
            "predicted": read[field],
            "correct": matches(field=field, predicted=read[field], expected=expected),
            "located": bool(
                label["bbox"]
                and got
                and got.page == label["page"]
                and same_place(predicted=got.bbox, label=tuple(label["bbox"]))
            ),
            "method": got.method if got else None,
            "matches": got.matches if got else None,
        }
    row = {
        "doc_id": record["doc_id"],
        "kind": record["kind"],
        "valid": valid,
        "errors": errors,
        "fields": fields,
    }
    if "degradation" in record:
        row["severity"] = (record["degradation"] or {}).get("severity")
    if "held_out" in record:
        row["held_out"] = bool(record["held_out"])
    return row


SEVERITIES = ("clean", "mild", "bad", "awful")


def group_table(rows: list[dict[str, Any]], groups: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Read and located share per field for each group of rows."""
    lines = [f"{'field':<16}" + "".join(f"{g + ' acc':>14}{g + ' loc':>14}" for g in groups)]
    for field in FIELDS:
        cells = []
        for group in groups.values():
            got = [r["fields"][field] for r in group]
            cells.append(f"{sum(f['correct'] for f in got) / len(got):>14.1%}")
            cells.append(f"{sum(f['located'] for f in got) / len(got):>14.1%}")
        lines.append(f"{field:<16}" + "".join(cells))
    return lines


def report(rows: list[dict[str, Any]]) -> str:
    """Accuracy tables by kind (with the share of valid invoices), then by scan severity and held-out
    layout when the labels carry them; older label sets have neither."""
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in sorted({r["kind"] for r in rows})}
    lines = group_table(rows, by_kind)
    if all(r["valid"] is not None for r in rows):
        lines.append(
            f"{'valid invoice':<16}"
            + "".join(f"{sum(r['valid'] for r in g) / len(g):>14.1%}{'':>14}" for g in by_kind.values())
        )
    lines.append(f"n = {len(rows)} (" + ", ".join(f"{k}: {len(g)}" for k, g in by_kind.items()) + ")")
    if any(r.get("severity") for r in rows):
        present = {r.get("severity") or "none" for r in rows}
        order = [s for s in (*SEVERITIES, "none") if s in present] + sorted(present - {*SEVERITIES, "none"})
        by_severity = {s: [r for r in rows if (r.get("severity") or "none") == s] for s in order}
        lines += [
            "",
            *group_table(rows, by_severity),
            "n = " + ", ".join(f"{s}: {len(g)}" for s, g in by_severity.items()),
        ]
    if any(r.get("held_out") for r in rows):
        split = {
            "seen": [r for r in rows if not r.get("held_out")],
            "held out": [r for r in rows if r.get("held_out")],
        }
        split = {k: g for k, g in split.items() if g}
        lines += [
            "",
            *group_table(rows, split),
            "n = " + ", ".join(f"{k}: {len(g)}" for k, g in split.items()),
        ]
    return "\n".join(lines)


def main() -> None:
    """Extract a split with Claude and write a run file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, help="a random sample of this many invoices (seed 0), not the first N")
    parser.add_argument("--budget", type=float, help="stop before an invoice would take spend past this many dollars")
    parser.add_argument(
        "--prompt-version",
        help="default: INVOICE_AGENT_PROMPTS, else the released version",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="one plain call per invoice instead of the pipeline",
    )
    parser.add_argument("--out", type=Path, default=Path("data/runs"))
    args = parser.parse_args()

    records = [json.loads(line) for line in (args.data / "labels.jsonl").open(encoding="utf-8")]
    records = [r for r in records if r["split"] == args.split]
    if args.limit and args.limit < len(records):
        records = random.Random(0).sample(records, args.limit)
    field_reader = ClaudeFieldReader(prompt_version=args.prompt_version)
    reader = InvoiceReader(field_reader)
    version = "plain" if args.plain else field_reader.prompts.version
    metadata = {"eval": "extraction", "split": args.split, "prompt_version": version}
    rows = []
    spent = 0.0
    for record in records:
        most = max((invoice_cost(r) for r in rows), default=0.002)  # guess the next invoice at the dearest so far
        if args.budget is not None and spent + most > args.budget:
            print(f"budget: stopping after {len(rows)} invoices, ${spent:.4f} spent")
            break
        path = args.data / record["file"]
        start = time.perf_counter()
        with tracing_context(metadata={**metadata, "doc_id": record["doc_id"]}):
            if args.plain:
                row = score(
                    record=record,
                    raw=field_reader.read_plain(path),
                    locations={},
                    valid=None,
                    errors=[],
                )
            else:
                result = reader.extract(path)
                row = score(
                    record=record,
                    raw=result.extraction.raw,
                    locations=result.extraction.locations,
                    valid=result.invoice is not None,
                    errors=result.errors,
                )
        row |= {
            "prompt_version": version,
            "model": field_reader.model,
            "seconds": time.perf_counter() - start,  # whole invoice: PDF load and OCR included
            "calls": [c.model_dump() for c in field_reader.take_calls()],
        }
        rows.append(row)
        spent += invoice_cost(row) if row["calls"] else 0.0
        print(f"{record['doc_id']}: {sum(f['correct'] for f in row['fields'].values())}/{len(FIELDS)}")
    wait_for_all_tracers()  # traces export in the background; exiting first drops the last ones

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"extraction_{args.split}_{version}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(report(rows))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
