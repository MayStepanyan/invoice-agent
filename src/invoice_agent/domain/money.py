"""Amounts and currencies as printed on English-language invoices.

Parsed by code rather than the model, so a misread digit fails loudly instead of passing as a value.
"""

from __future__ import annotations

import re
from decimal import Decimal

ISO_CURRENCIES = frozenset({"USD", "GBP", "EUR"})
CURRENCY_SYMBOLS = {"$": "USD", "US$": "USD", "£": "GBP", "€": "EUR"}

CENT = Decimal("0.01")

# "1,234.56" or "1234.56", at most two decimals.
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?")
# Any currency symbol or code; longest first so "US$" wins over "$".
_MARKERS = "|".join(re.escape(m) for m in sorted([*CURRENCY_SYMBOLS, *ISO_CURRENCIES], key=len, reverse=True))
_CURRENCY_BEFORE = re.compile(rf"^(?:{_MARKERS})\s*", re.IGNORECASE)  # "$4,622.08"
_CURRENCY_AFTER = re.compile(rf"\s*(?:{_MARKERS})$", re.IGNORECASE)  # "4622.08 USD"


def parse_amount(text: str) -> Decimal:
    """`"$4,622.08"`, `"4622.08 USD"`, `"£ 9,237.62"` -> `Decimal("4622.08")`, always two places.

    Raises:
        ValueError: Not a single amount, e.g. empty, letters only, or two decimal points.
    """
    number = strip_currency(text.strip())
    if not _AMOUNT.fullmatch(number):
        raise ValueError(f"not an amount: {text!r}")
    return Decimal(number.replace(",", "")).quantize(CENT)


def parse_currency(text: str) -> str:
    """`"$"` / `"usd"` / `"US$"` -> `"USD"`; `"£"` -> `"GBP"`; `"€"` -> `"EUR"`.

    Raises:
        ValueError: Not a currency in ISO_CURRENCIES.
    """
    marker = text.strip().upper()
    code = CURRENCY_SYMBOLS.get(marker, marker)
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
    """The currency a printed word or phrase names, bare (`"£"`) or glued to an amount (`"$2,488.63"`).

    None otherwise, so "EUROPE" is not EUR.
    """
    text = text.strip()
    if is_currency_marker(text):
        return parse_currency(text)
    for pattern in (_CURRENCY_BEFORE, _CURRENCY_AFTER):
        match = pattern.search(text)
        if match and _AMOUNT.fullmatch(pattern.sub("", text)):
            return parse_currency(match.group())
    return None


def strip_currency(text: str) -> str:
    """`text` without a leading or trailing currency marker: `"$4,622.08"` -> `"4,622.08"`."""
    return _CURRENCY_AFTER.sub("", _CURRENCY_BEFORE.sub("", text))
