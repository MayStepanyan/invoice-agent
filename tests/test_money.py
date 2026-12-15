from decimal import Decimal

import pytest

from invoice_agent.domain.money import parse_amount, parse_currency


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4622.08", "4622.08"),
        ("4,622.08", "4622.08"),
        ("$4,622.08", "4622.08"),
        ("£ 9,237.62", "9237.62"),
        ("4622.08 USD", "4622.08"),
        ("USD 4,622.08", "4622.08"),
        ("1,234,567.89", "1234567.89"),
        ("84.5", "84.50"),
        ("100", "100.00"),
        ("  342.38 ", "342.38"),
    ],
)
def test_parse_amount(text: str, expected: str) -> None:
    amount = parse_amount(text)
    assert amount == Decimal(expected)
    assert amount.as_tuple().exponent == -2


@pytest.mark.parametrize("text", ["", "   ", "abc", "12.3.4", "1,2,3.4.5", "$", "4622.08 and 12.00"])
def test_parse_amount_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_amount(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("USD", "USD"),
        ("usd", "USD"),
        (" $ ", "USD"),
        ("US$", "USD"),
        ("£", "GBP"),
        ("GBP", "GBP"),
        ("€", "EUR"),
        ("eur", "EUR"),
    ],
)
def test_parse_currency(text: str, expected: str) -> None:
    assert parse_currency(text) == expected


@pytest.mark.parametrize("text", ["", "XYZ", "dollars and cents", "¥"])
def test_parse_currency_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_currency(text)
