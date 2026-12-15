"""The validated invoice: each field with its value, where it was printed and how sure we are."""

from __future__ import annotations

import re
from decimal import Decimal

from pydantic import BaseModel, field_validator

from invoice_agent.document import Box
from invoice_agent.money import ISO_CURRENCIES


class Located[T](BaseModel):
    """A field's parsed value with the text it came from, where it was printed and its confidence."""

    value: T
    text: str  # as the extractor returned it, before parsing
    page: int | None  # None when the text was not found on any page
    bbox: Box | None
    confidence: float  # 0..1


class Invoice(BaseModel):
    """The fields matching needs, validated; building one fails on a field that makes no sense."""

    po_number: Located[str] | None  # None: no PO printed, which sends the invoice to candidate search
    invoice_number: Located[str]
    vendor_name: Located[str]
    currency: Located[str]
    total_amount: Located[Decimal]

    @field_validator("po_number")
    @classmethod
    def canonical_po_number(cls, field: Located[str] | None) -> Located[str] | None:
        """Store the PO as `PO-<digits>`, whatever form the vendor printed."""
        if field is None:
            return None
        po = canonical_po(field.value)
        if po is None:
            raise ValueError(f"no PO number in {field.value!r}")
        return field.model_copy(update={"value": po})

    @field_validator("invoice_number")
    @classmethod
    def invoice_number_not_empty(cls, field: Located[str]) -> Located[str]:
        if not field.value.strip():
            raise ValueError("empty")
        return field.model_copy(update={"value": field.value.strip()})

    @field_validator("currency")
    @classmethod
    def currency_is_supported(cls, field: Located[str]) -> Located[str]:
        if field.value not in ISO_CURRENCIES:
            raise ValueError(f"{field.value!r} is not one of {sorted(ISO_CURRENCIES)}")
        return field

    @field_validator("total_amount")
    @classmethod
    def total_is_positive(cls, field: Located[Decimal]) -> Located[Decimal]:
        if field.value <= 0:
            raise ValueError("must be greater than zero")
        return field

    @property
    def vendor_key(self) -> str:
        """The vendor name as looked up in the vendor table."""
        return normalize_vendor(self.vendor_name.value)


def canonical_po(text: str) -> str | None:
    """`"PO 123456"`, `"PO123456"`, `"123456"` -> `"PO-123456"`; no digits -> None."""
    digits = re.sub(r"\D", "", text)
    return f"PO-{digits}" if digits else None


def normalize_vendor(name: str) -> str:
    """Lookup key for a vendor name: `"Johnston, LLC."` and `"johnston llc"` give the same key.

    Keep the legal suffix: "Acme Ltd" and "Acme Group Ltd" must stay different vendors.
    """
    name = name.casefold().replace("&", " and ")
    return " ".join(re.sub(r"[^\w\s]|_", " ", name).split())
