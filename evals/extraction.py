"""Field-level extraction accuracy on the synthetic set, split by digital vs scanned.

    uv run python -m evals.extraction --split dev            # calls the Claude API once per invoice
    uv run python -m evals.extraction --split dev --limit 5

A field is correct when the extracted text normalizes to the labelled value; it is located when its
box is in the labelled place on the right page (see `same_place`). Per-invoice results go to --out.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from invoice_agent.document import Box
from invoice_agent.extract import ClaudeExtractor
from invoice_agent.money import parse_amount, parse_currency
from invoice_agent.pipeline import Result, extract_invoice
from invoice_agent.schema import canonical_po, normalize_vendor

FIELDS = ("po_number", "invoice_number", "vendor_name", "currency", "total_amount")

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
    if field == "vendor_name":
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
    return (box[2] - box[0]) * (box[3] - box[1])


def same_place(predicted: Box, label: Box) -> bool:
    """IoU >= 0.5, or the predicted box's centre inside the label's: OCR boxes hug the ink, so a
    one-character value like "€" is boxed right but overlaps its font-height label box by less."""
    cx, cy = (predicted[0] + predicted[2]) / 2, (predicted[1] + predicted[3]) / 2
    return iou(predicted, label) >= 0.5 or (label[0] <= cx <= label[2] and label[1] <= cy <= label[3])


def score(record: dict[str, Any], result: Result) -> dict[str, Any]:
    """One invoice's row: per field, whether it was read right and boxed in the right place."""
    raw = result.raw.model_dump()
    fields = {}
    for field in FIELDS:
        label = record["fields"].get(field) or {"value": None, "bbox": None, "page": None}
        expected = label["value"] if label.get("text") else None
        got = result.locations.get(field)
        fields[field] = {
            "expected": str(expected) if expected is not None else None,
            "predicted": raw[field],
            "correct": matches(field=field, predicted=raw[field], expected=expected),
            "located": bool(
                label["bbox"] and got and got.page == label["page"] and same_place(predicted=got.bbox, label=tuple(label["bbox"]))
            ),
            "method": got.method if got else None,
            "matches": got.matches if got else None,
        }
    return {
        "doc_id": record["doc_id"],
        "kind": record["kind"],
        "valid": result.invoice is not None,
        "errors": result.errors,
        "fields": fields,
    }


def report(rows: list[dict[str, Any]]) -> str:
    """Accuracy table: read and located share per field and kind, then the share of valid invoices."""
    kinds = sorted({r["kind"] for r in rows})
    lines = [f"{'field':<16}" + "".join(f"{k + ' acc':>14}{k + ' loc':>14}" for k in kinds)]
    for field in FIELDS:
        cells = []
        for kind in kinds:
            group = [r["fields"][field] for r in rows if r["kind"] == kind]
            cells.append(f"{sum(f['correct'] for f in group) / len(group):>14.1%}")
            cells.append(f"{sum(f['located'] for f in group) / len(group):>14.1%}")
        lines.append(f"{field:<16}" + "".join(cells))
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r["valid"])
    lines.append(f"{'valid invoice':<16}" + "".join(f"{sum(v) / len(v):>14.1%}{'':>14}" for v in (by_kind[k] for k in kinds)))
    lines.append(f"n = {len(rows)} (" + ", ".join(f"{k}: {len(by_kind[k])}" for k in kinds) + ")")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=Path("data/runs"))
    args = parser.parse_args()

    records = [json.loads(line) for line in (args.data / "labels.jsonl").open(encoding="utf-8")]
    records = [r for r in records if r["split"] == args.split][: args.limit]
    extractor = ClaudeExtractor()
    rows = []
    for record in records:
        result = extract_invoice(path=args.data / record["file"], extractor=extractor)
        rows.append(score(record=record, result=result))
        print(f"{record['doc_id']}: {sum(f['correct'] for f in rows[-1]['fields'].values())}/{len(FIELDS)}")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"extraction_{args.split}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(report(rows))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
