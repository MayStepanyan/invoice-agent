"""Amounts and currencies as printed on English-language invoices, parsed by code rather than the LLM."""

from __future__ import annotations

import re
from decimal import Decimal

ISO_CURRENCIES = frozenset({"USD", "GBP", "EUR"})
SYMBOLS = {"$": "USD", "US$": "USD", "£": "GBP", "€": "EUR"}

CENT = Decimal("0.01")

# "1,234.56" or "1234.56", at most two decimals.
AMOUNT_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?")
# Any currency symbol or code; longest first so "US$" wins over "$".
CURRENCY_MARKERS = "|".join(
    re.escape(m) for m in sorted([*SYMBOLS, *ISO_CURRENCIES], key=len, reverse=True)
)
CURRENCY_BEFORE = re.compile(rf"^(?:{CURRENCY_MARKERS})\s*", re.IGNORECASE)  # "$4,622.08"
CURRENCY_AFTER = re.compile(rf"\s*(?:{CURRENCY_MARKERS})$", re.IGNORECASE)  # "4622.08 USD"


def parse_amount(text: str) -> Decimal:
    """`"$4,622.08"`, `"4622.08 USD"`, `"£ 9,237.62"` -> `Decimal("4622.08")`, always two places.

    Raises:
        ValueError: Not a single amount, e.g. empty, letters only, or two decimal points.
    """
    number = strip_currency(text.strip())
    if not AMOUNT_PATTERN.fullmatch(number):
        raise ValueError(f"not an amount: {text!r}")
    return Decimal(number.replace(",", "")).quantize(CENT)


def parse_currency(text: str) -> str:
    """`"$"` / `"usd"` / `"US$"` -> `"USD"`; `"£"` -> `"GBP"`; `"€"` -> `"EUR"`.

    Raises:
        ValueError: Not a currency in ISO_CURRENCIES.
    """
    marker = text.strip().upper()
    code = SYMBOLS.get(marker, marker)
    if code not in ISO_CURRENCIES:
        raise ValueError(f"not a supported currency: {text!r}")
    return code


def is_currency_marker(text: str) -> bool:
    """Whether `text` is only a currency symbol or code, like "$" or "usd"."""
    try:
        parse_currency(text)
    except ValueError:
        return False
    return True


def currency_of(text: str) -> str | None:
    """The currency a printed word or phrase names: a bare marker (`"£"`, `"usd"`) or one glued to an
    amount (`"$2,488.63"`, `"4622.08 USD"`); None otherwise, so "EUROPE" is not EUR."""
    text = text.strip()
    if is_currency_marker(text):
        return parse_currency(text)
    for pattern in (CURRENCY_BEFORE, CURRENCY_AFTER):
        match = pattern.search(text)
        if match and AMOUNT_PATTERN.fullmatch(pattern.sub("", text)):
            return parse_currency(match.group())
    return None


def strip_currency(text: str) -> str:
    return CURRENCY_AFTER.sub("", CURRENCY_BEFORE.sub("", text))
