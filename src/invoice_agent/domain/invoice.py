"""The validated invoice: each field with its value, where it was printed and how sure we are."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Literal, get_args

from pydantic import BaseModel, field_validator

from invoice_agent.domain.money import ISO_CURRENCIES

FieldName = Literal["po_number", "invoice_number", "vendor_name", "currency", "total_amount"]
INVOICE_FIELDS: tuple[FieldName, ...] = get_args(FieldName)

# Defined here rather than in `reading.document` so the domain stays free of PDF code.
Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points, top-left origin


class LocatedField[T](BaseModel):
    """A field's parsed value with the text it came from, where it was printed and its confidence."""

    value: T
    text: str  # as the model read it, before parsing
    page: int | None  # None when the text was not found on any page
    bbox: Box | None
    confidence: float  # 0..1


class Invoice(BaseModel):
    """The fields matching needs; building one fails on a field that makes no sense."""

    # None: no PO printed, which sends the invoice to candidate search.
    po_number: LocatedField[str] | None
    invoice_number: LocatedField[str]
    vendor_name: LocatedField[str]
    currency: LocatedField[str]
    total_amount: LocatedField[Decimal]

    @field_validator("po_number")
    @classmethod
    def canonical_po_number(cls, field: LocatedField[str] | None) -> LocatedField[str] | None:
        """Store the PO as `PO-<digits>`, whatever form the vendor printed."""
        if field is None:
            return None
        po = canonical_po(field.value)
        if po is None:
            raise ValueError(f"no PO number in {field.value!r}")
        return field.model_copy(update={"value": po})

    @field_validator("invoice_number")
    @classmethod
    def invoice_number_not_empty(cls, field: LocatedField[str]) -> LocatedField[str]:
        """An invoice number of only whitespace is a misread."""
        if not field.value.strip():
            raise ValueError("empty")
        return field.model_copy(update={"value": field.value.strip()})

    @field_validator("currency")
    @classmethod
    def currency_is_supported(cls, field: LocatedField[str]) -> LocatedField[str]:
        """Only ISO codes in `ISO_CURRENCIES`."""
        if field.value not in ISO_CURRENCIES:
            raise ValueError(f"{field.value!r} is not one of {sorted(ISO_CURRENCIES)}")
        return field

    @field_validator("total_amount")
    @classmethod
    def total_is_positive(cls, field: LocatedField[Decimal]) -> LocatedField[Decimal]:
        """Credit notes are out of scope."""
        if field.value <= 0:
            raise ValueError("must be greater than zero")
        return field

    @property
    def vendor_key(self) -> str:
        """The vendor name as looked up in the vendor table."""
        return normalize_vendor(self.vendor_name.value)


_DIGIT_LOOKALIKES = str.maketrans("OQDILBSGZ", "001118562")


def canonical_po(text: str) -> str | None:
    """`"PO 123456"`, `"PO12345B"` -> `"PO-123456"`, `"PO-123458"`; no digits -> None.

    Letters after the prefix are read as the digits they look like: OCR and typists swap them.
    """
    if not re.search(r"\d", text):
        return None
    number = re.sub(r"^\W*P\W*O\W*", "", text.upper()).translate(_DIGIT_LOOKALIKES)
    digits = re.sub(r"\D", "", number)
    return f"PO-{digits}" if digits else None


def normalize_vendor(name: str) -> str:
    """Lookup key for a vendor name: `"Johnston, LLC."` and `"johnston llc"` give the same key.

    Keep the legal suffix: "Acme Ltd" and "Acme Group Ltd" must stay different vendors.
    """
    name = name.casefold().replace("&", " and ")
    return " ".join(re.sub(r"[^\w\s]|_", " ", name).split())
