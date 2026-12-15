from decimal import Decimal

import pytest

from invoice_agent.domain.invoice import Invoice, LocatedField
from invoice_agent.purchasing import (
    POMatcher,
    PurchaseOrder,
    ReviewReason,
    Tolerance,
    low_confidence_fields,
    one_digit_apart,
)

MATCHER = POMatcher(Tolerance(pct=Decimal("0.01"), abs=Decimal("5.00")))


def located[T](value: T, confidence: float = 1.0) -> LocatedField[T]:
    return LocatedField(value=value, text=str(value), page=1, bbox=None, confidence=confidence)


def invoice(
    po: str | None = "PO-551203",
    total: str = "1440.00",
    currency: str = "GBP",
    confidence: dict[str, float] | None = None,
) -> Invoice:
    confidence = confidence or {}
    return Invoice(
        po_number=located(po, confidence.get("po_number", 1.0)) if po else None,
        invoice_number=located("INV-1", confidence.get("invoice_number", 1.0)),
        vendor_name=located("Acme Ltd", confidence.get("vendor_name", 1.0)),
        currency=located(currency, confidence.get("currency", 1.0)),
        total_amount=located(Decimal(total), confidence.get("total_amount", 1.0)),
    )


def po(
    number: str,
    amount: str,
    currency: str = "GBP",
    vendor_id: str = "V1",
    status: str = "open",
) -> PurchaseOrder:
    return PurchaseOrder(
        po_number=number,
        vendor_id=vendor_id,
        amount=Decimal(amount),
        currency=currency,
        status=status,
    )


def test_reason_values_are_the_eval_labels() -> None:
    assert ReviewReason.PO_TAKEN == "po_belongs_to_other_vendor_or_invoice"
    assert ReviewReason.NO_PO_PRINTED == "no_po_on_invoice"


@pytest.mark.parametrize(
    ("total", "limit"),
    [
        ("1440.00", "5.00"),  # capped at 5.00
        ("100.00", "1.00"),  # 1%
        ("123.45", "1.23"),  # 1%, rounded down
    ],
)
def test_tolerance_limit(total: str, limit: str) -> None:
    assert MATCHER.tolerance.limit(Decimal(total)) == Decimal(limit)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        ("1435.00", None),  # 5.00 off: the absolute limit, inclusive
        ("1445.00", None),
        ("1434.99", ReviewReason.AMOUNT_OUT_OF_TOLERANCE),  # 5.01 off
        ("1445.01", ReviewReason.AMOUNT_OUT_OF_TOLERANCE),
    ],
)
def test_amount_tolerance_boundary(amount: str, expected: ReviewReason | None) -> None:
    assert MATCHER.check_amount(invoice(), po("PO-1", amount)) == expected


def test_other_currency_fails_even_at_the_same_amount() -> None:
    assert MATCHER.check_amount(invoice(), po("PO-1", "1440.00", "USD")) == ReviewReason.CURRENCY_MISMATCH


@pytest.mark.parametrize(
    ("printed", "found", "expected"),
    [
        (None, po("PO-1", "1440"), ReviewReason.NO_PO_PRINTED),
        ("PO-1", None, ReviewReason.NO_OPEN_PO),
        ("PO-1", po("PO-1", "1440", vendor_id="V2"), ReviewReason.PO_TAKEN),
        ("PO-1", po("PO-1", "1440", status="paid"), ReviewReason.PO_NOT_OPEN),
        ("PO-1", po("PO-1", "1440"), None),
    ],
)
def test_check_po(printed: str | None, found: PurchaseOrder | None, expected: ReviewReason | None) -> None:
    assert MATCHER.check_po(invoice(printed), "V1", found) == expected


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("PO-551203", "PO-551208", True),  # one digit replaced
        ("PO-551203", "PO-550213", False),  # two digits swapped, not neighbours
        ("PO-551203", "PO-551230", True),  # neighbours swapped
        ("PO-551203", "PO-551203", False),
        ("PO-551203", "PO-5512030", False),
        ("PO-551203", "PO-551298", False),  # two digits replaced
    ],
)
def test_one_digit_apart(a: str, b: str, expected: bool) -> None:
    assert one_digit_apart(a, b) is expected


def test_near_number_needs_amount_to_agree() -> None:
    open_pos = [po("PO-551203", "1440.00"), po("PO-551299", "1440.00")]
    assert MATCHER.near_number(invoice("PO-551208"), open_pos) == open_pos[0]
    assert MATCHER.near_number(invoice("PO-551208", total="900.00"), open_pos) is None
    assert MATCHER.near_number(invoice("PO-551208", currency="USD"), open_pos) is None


def test_two_near_numbers_are_ambiguous() -> None:
    open_pos = [po("PO-700001", "1440.00"), po("PO-700003", "1441.00")]
    assert MATCHER.near_number(invoice("PO-700002", total="1440.50"), open_pos) is None


def test_candidates_closest_first_same_currency_within_window() -> None:
    open_pos = [
        po("PO-A", "1500.00"),
        po("PO-B", "1440.00", "USD"),
        po("PO-C", "1441.00"),
        po("PO-D", "1600.00"),  # 11% off: outside the window
        po("PO-E", "1380.00"),
        po("PO-F", "1400.00"),
    ]
    found = MATCHER.candidates(invoice(), open_pos)
    assert [c.po_number for c in found] == ["PO-C", "PO-F", "PO-A"]  # MAX_CANDIDATES
    assert [c.within_tolerance for c in found] == [True, False, False]
    assert found[0].model_dump(mode="json") == {
        "po_number": "PO-C",
        "amount": "1441.00",
        "currency": "GBP",
        "within_tolerance": True,
    }


def test_low_confidence_fields() -> None:
    assert low_confidence_fields(invoice()) == []
    assert low_confidence_fields(
        invoice(None, confidence={"total_amount": 0.3, "vendor_name": 0.49, "currency": 0.5})
    ) == [
        "vendor_name",
        "total_amount",
    ]
