"""PDF in, validated invoice or the reasons it failed out."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from invoice_agent.domain.invoice import INVOICE_FIELDS, Invoice
from invoice_agent.domain.money import parse_amount, parse_currency
from invoice_agent.reading.document import Document, load_document
from invoice_agent.reading.llm import (
    Citations,
    FieldReader,
    NumberedWords,
    RawFields,
    number_words,
)
from invoice_agent.reading.locate import (
    FIELD_LABELS,
    Location,
    field_confidence,
    from_citation,
    search_field,
)

_PARSERS: dict[str, Callable[[str], Any]] = {
    "currency": parse_currency,
    "total_amount": parse_amount,
}


class Extraction(BaseModel):
    """What the two model calls produced, before any parsing."""

    raw: RawFields
    citations: Citations | None  # None when nothing was read, so nothing was located
    locations: dict[str, Location | None]


class BuildResult(BaseModel):
    """An `Invoice`, or why one could not be built."""

    invoice: Invoice | None
    errors: list[str]  # why the invoice could not be built; empty when `invoice` is set


class ExtractionResult(BaseModel):
    """Everything one PDF read produced, for the demo and evals."""

    document: Document
    extraction: Extraction
    invoice: Invoice | None
    errors: list[str]  # why the invoice could not be built; empty when `invoice` is set


class InvoiceReader:
    """Document -> `Extraction` -> `Invoice`, over a `FieldReader` for the model calls."""

    def __init__(self, field_reader: FieldReader) -> None:
        self.field_reader = field_reader

    def read(self, document: Document, hints: str | None = None) -> Extraction:
        """The fields as printed, then where each was printed."""
        raw = self.field_reader.read(document, hints=hints)
        read = _read_text(raw)
        if not read:
            return Extraction(raw=raw, citations=None, locations={})
        numbered = number_words(document)
        citations = self.field_reader.locate(document, raw, numbered)
        locations = _locate_fields(read=read, citations=citations, numbered=numbered, document=document)
        return Extraction(raw=raw, citations=citations, locations=locations)

    def extract(self, path: str | Path) -> ExtractionResult:
        """Load, read, locate, parse and validate.

        Never raises for a bad invoice: what went wrong is in `errors`.
        """
        document = load_document(path)
        extraction = self.read(document)
        built = self.build(extraction)
        return ExtractionResult(
            document=document,
            extraction=extraction,
            invoice=built.invoice,
            errors=built.errors,
        )

    @staticmethod
    def build(extraction: Extraction, verified: frozenset[str] = frozenset()) -> BuildResult:
        """Parse and validate the read text; no model call, so it reruns cheaply after a correction.

        `verified` fields were typed by a reviewer: confidence 1.0 wherever they were printed.
        """
        fields, errors = _parse_fields(read=_read_text(extraction.raw), locations=extraction.locations)
        for name in verified & fields.keys():
            if fields[name] is not None:
                fields[name]["confidence"] = 1.0
        if errors:
            return BuildResult(invoice=None, errors=errors)
        try:
            return BuildResult(invoice=Invoice.model_validate(fields), errors=[])
        except ValidationError as error:
            return BuildResult(
                invoice=None,
                errors=[f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()],
            )


def _read_text(raw: RawFields) -> dict[str, str]:
    return {name: text for name, text in raw.model_dump().items() if text is not None}


def _locate_fields(
    read: dict[str, str],
    citations: Citations,
    numbered: NumberedWords,
    document: Document,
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
            location = search_field(text=text, document=document, labels=FIELD_LABELS[name], near=near)
        locations[name] = location
    return locations


def _parse_fields(read: dict[str, str], locations: dict[str, Location | None]) -> tuple[dict[str, Any], list[str]]:
    """`Invoice` input: parsed values with their boxes and confidence, plus the parse errors.

    A field that was not read stays None.
    """
    fields: dict[str, Any] = dict.fromkeys(INVOICE_FIELDS)
    errors: list[str] = []
    for name, text in read.items():
        value, parsed = text, True
        if name in _PARSERS:
            try:
                value = _PARSERS[name](text)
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
