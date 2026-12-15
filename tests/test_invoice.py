from decimal import Decimal
from typing import Any

import pytest
from pydantic import ValidationError

from invoice_agent.domain.invoice import Invoice, canonical_po, normalize_vendor


def located(value: Any, text: str | None = None) -> dict[str, Any]:
    return {
        "value": value,
        "text": text or str(value),
        "page": 1,
        "bbox": (0, 0, 10, 10),
        "confidence": 1.0,
    }


def fields(**overrides: Any) -> dict[str, Any]:
    base = {
        "po_number": located("PO 551203"),
        "invoice_number": located("INV-004217"),
        "vendor_name": located("Acme Industrial Supply Ltd"),
        "currency": located("GBP", "£"),
        "total_amount": located(Decimal("1440.00"), "1,440.00"),
    }
    return base | overrides


def test_valid_invoice() -> None:
    invoice = Invoice.model_validate(fields())
    assert invoice.po_number is not None
    assert invoice.po_number.value == "PO-551203"
    assert invoice.po_number.text == "PO 551203"
    assert invoice.total_amount.value == Decimal("1440.00")


def test_missing_po_is_allowed() -> None:
    assert Invoice.model_validate(fields(po_number=None)).po_number is None


@pytest.mark.parametrize(
    "override",
    [
        {"invoice_number": located("")},
        {"invoice_number": located("   ")},
        {"currency": located("XYZ")},
        {"total_amount": located(Decimal("0.00"))},
        {"total_amount": located(Decimal("-12.00"))},
        {"po_number": located("no PO")},
    ],
)
def test_invalid_fields(override: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Invoice.model_validate(fields(**override))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PO-551203", "PO-551203"),
        ("PO 551203", "PO-551203"),
        ("PO551203", "PO-551203"),
        ("551203", "PO-551203"),
        ("PO #551203", "PO-551203"),
        ("PO 55l2O3", "PO-551203"),  # OCR letters for digits
        ("P.O. 5070BB", "PO-507088"),
        ("SEE ATTACHED", None),
        ("n/a", None),
        ("", None),
    ],
)
def test_canonical_po(text: str, expected: str | None) -> None:
    assert canonical_po(text) == expected


def test_normalize_vendor_ignores_case_and_punctuation() -> None:
    assert normalize_vendor("Johnston, LLC.") == normalize_vendor("johnston llc")
    assert normalize_vendor("Velez, Lopez and Smith") == normalize_vendor("Velez Lopez and Smith")
    assert normalize_vendor("  Mitchell-James ") == normalize_vendor("Mitchell-James")


def test_normalize_vendor_keeps_near_duplicates_apart() -> None:
    assert normalize_vendor("Johnston LLC") != normalize_vendor("Johnston Group LLC")
    assert normalize_vendor("Acme Ltd") != normalize_vendor("Acme Inc")


def test_vendor_key() -> None:
    assert Invoice.model_validate(fields()).vendor_key == normalize_vendor("Acme Industrial Supply Ltd")
