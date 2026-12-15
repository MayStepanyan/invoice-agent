"""Ingestion and locating against the generated set; skipped until `synthetic.generate` has run."""

import json
from pathlib import Path

import pytest
from conftest import needs_tesseract

from evals.extraction import FIELDS, same_place
from invoice_agent.reading.document import TextSource, load_document
from invoice_agent.reading.locate import FIELD_LABELS, search_field

DATA = Path(__file__).parents[1] / "data" / "synthetic"
pytestmark = pytest.mark.skipif(not (DATA / "labels.jsonl").exists(), reason="no generated data")


def records(kind: str) -> list[dict]:
    rows = [json.loads(line) for line in (DATA / "labels.jsonl").open(encoding="utf-8")]
    return [r for r in rows if r["kind"] == kind]


def located_share(kind: str) -> float:
    hits = total = 0
    for record in records(kind):
        document = load_document(DATA / record["file"])
        assert all(p.source is (TextSource.TEXT_LAYER if kind == "digital" else TextSource.OCR) for p in document.pages)
        found = {}
        for field in sorted(FIELDS, key=lambda f: f != "total_amount"):
            label = record["fields"].get(field)
            if not label or not label["text"]:
                continue
            total += 1
            near = found.get("total_amount") if field == "currency" else None
            location = found[field] = search_field(label["text"], document, FIELD_LABELS[field], near)
            hits += bool(location and location.page == label["page"] and same_place(location.bbox, tuple(label["bbox"])))
    return hits / total


def test_digital_fields_are_located() -> None:
    assert located_share("digital") == 1.0


@needs_tesseract
def test_scanned_fields_are_mostly_located() -> None:
    assert located_share("scanned") >= 0.8
