"""PDF in, validated invoice or the reasons it failed out."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from invoice_agent import document as doc
from invoice_agent.extract import (
    Citations,
    Extractor,
    NumberedWords,
    RawFields,
    number_words,
)
from invoice_agent.locate import (
    LABELS,
    Location,
    field_confidence,
    from_citation,
    locate,
)
from invoice_agent.money import parse_amount, parse_currency
from invoice_agent.schema import Invoice

PARSERS: dict[str, Callable[[str], Any]] = {
    "currency": parse_currency,
    "total_amount": parse_amount,
}


class Result(BaseModel):
    document: doc.Document
    raw: RawFields
    citations: Citations | None  # None when nothing was read, so nothing was located
    locations: dict[str, Location | None]
    invoice: Invoice | None
    errors: list[str]  # why the invoice could not be built; empty when `invoice` is set


def extract_invoice(path: str | Path, extractor: Extractor) -> Result:
    """Load the PDF, read the fields, locate them, then parse and validate.

    Never raises for a bad invoice: what went wrong is in `Result.errors`.
    """
    document = doc.load(path)
    raw, citations, locations = read_and_locate(document=document, extractor=extractor)
    invoice, errors = build_invoice(raw=raw, locations=locations)
    return Result(
        document=document,
        raw=raw,
        citations=citations,
        locations=locations,
        invoice=invoice,
        errors=errors,
    )


def read_and_locate(
    document: doc.Document, extractor: Extractor, hints: str | None = None
) -> tuple[RawFields, Citations | None, dict[str, Location | None]]:
    """The two model calls: the fields as printed, then where each was printed."""
    raw = extractor.read(document, hints=hints)
    read = {name: text for name, text in raw.model_dump().items() if text is not None}
    if not read:  # nothing read, nothing to locate
        return raw, None, {}
    numbered = number_words(document)
    citations = extractor.locate(document, raw, numbered)
    locations = locate_fields(
        read=read, citations=citations, numbered=numbered, document=document
    )
    return raw, citations, locations


def build_invoice(
    raw: RawFields,
    locations: dict[str, Location | None],
    verified: frozenset[str] = frozenset(),
) -> tuple[Invoice | None, list[str]]:
    """Parse and validate the read text; no model call, so it reruns cheaply after a correction.

    `verified` fields were typed by a reviewer: confidence 1.0 wherever they were printed.
    """
    read = {name: text for name, text in raw.model_dump().items() if text is not None}
    fields, errors = parse_fields(read=read, locations=locations)
    for name in verified & fields.keys():
        if fields[name] is not None:
            fields[name]["confidence"] = 1.0
    if errors:
        return None, errors
    try:
        return Invoice.model_validate(fields), []
    except ValidationError as error:
        return None, [
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
        ]


def locate_fields(
    read: dict[str, str],
    citations: Citations,
    numbered: NumberedWords,
    document: doc.Document,
) -> dict[str, Location | None]:
    """Each read field's location: its citation when usable, else a text search."""
    cited = {c.field: c.word_ids for c in citations.citations}
    locations: dict[str, Location | None] = {}
    # The total goes first: a searched currency takes the copy nearest to it.
    for name in sorted(read, key=lambda n: n != "total_amount"):
        text = read[name]
        location = from_citation(
            word_ids=cited.get(name, []),
            numbered=numbered,
            document=document,
            text=text,
        )
        if location is None:
            near = locations.get("total_amount") if name == "currency" else None
            location = locate(
                text=text, document=document, labels=LABELS[name], near=near
            )
        locations[name] = location
    return locations


def parse_fields(
    read: dict[str, str], locations: dict[str, Location | None]
) -> tuple[dict[str, Any], list[str]]:
    """`Invoice` input built from the read text: parsed values with their boxes and confidence.

    Returns the fields and the parse errors; a field that was not read stays None.
    """
    fields: dict[str, Any] = dict.fromkeys(RawFields.model_fields)
    errors: list[str] = []
    for name, text in read.items():
        value, parsed = text, True
        if name in PARSERS:
            try:
                value = PARSERS[name](text)
            except ValueError as error:
                errors.append(f"{name}: {error}")
                parsed = False
        location = locations.get(name)
        fields[name] = {
            "value": value,
            "text": text,
            "page": location.page if location else None,
            "bbox": location.bbox if location else None,
            "confidence": field_confidence(location=location, parsed=parsed),
        }
    return fields, errors
