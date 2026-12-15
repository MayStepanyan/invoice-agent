"""Fictional vendors: the ones that send invoices, plus look-alikes that only sit in the vendor table."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from faker import Faker

CURRENCIES = ("USD", "GBP", "EUR")
CURRENCY_LOCALE = {"USD": "en_US", "GBP": "en_GB", "EUR": "en_GB"}
INVOICE_PATTERNS = ["INV-{d6}", "{d4}/{d3}", "R{A2}{d5}", "{d2}-{d5}", "INV{d7}", "{A3}{d6}"]
# How a vendor prints our PO number; the canonical form is always PO-<6 digits>.
PO_STYLES = ["PO-{d6}", "PO{d6}", "PO {d6}", "{d6}"]
ORDER_REF_PATTERNS = ["SO-{d5}", "{d7}", "OC{d6}", "{d6}"]
NAME_INFIXES = ["Group", "Holdings", "International", "Services", "Trading", "Industries"]
LEGAL_SUFFIXES = {"Ltd", "PLC", "LLC", "Inc"}


@dataclass(frozen=True)
class Vendor:
    vendor_id: str
    name: str
    address: str
    tax_id: str
    currency: str
    locale: str
    invoice_pattern: str  # empty for distractors, which never invoice
    po_style: str
    order_ref_pattern: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def make_vendors(n: int, seed: int) -> list[Vendor]:
    """`n` invoicing vendors with unique names; each keeps its patterns across all its invoices."""
    rng = random.Random(seed)
    vendors: list[Vendor] = []
    names: set[str] = set()
    while len(vendors) < n:
        currency = rng.choices(CURRENCIES, weights=[5, 3, 2])[0]
        fake = seeded_faker(currency=currency, rng=rng)
        name = fake.company()
        if name in names:
            continue
        names.add(name)
        vendors.append(
            Vendor(
                vendor_id=f"V{len(vendors):04d}",
                name=name,
                address=two_lines(fake.address()),
                tax_id=random_tax_id(currency=currency, rng=rng),
                currency=currency,
                locale=CURRENCY_LOCALE[currency],
                invoice_pattern=rng.choice(INVOICE_PATTERNS),
                po_style=rng.choice(PO_STYLES),
                order_ref_pattern=rng.choice(ORDER_REF_PATTERNS),
            )
        )
    return vendors


def make_distractors(vendors: list[Vendor], n_random: int, seed: int) -> list[Vendor]:
    """Vendor-table rows that never invoice: one near-duplicate name per vendor, plus `n_random` others.

    Near-duplicates ("Acme Ltd" vs "Acme Group Ltd") are what make fuzzy vendor matching hard.
    """
    rng = random.Random(seed + 1)
    # (name, currency, address) for every candidate, look-alikes first.
    candidates: list[tuple[str, str, str]] = []
    for vendor in vendors:
        fake = seeded_faker(currency=vendor.currency, rng=rng)
        candidates.append((near_duplicate(name=vendor.name, rng=rng), vendor.currency, two_lines(fake.address())))

    names = {v.name for v in vendors}
    tax_ids = {v.tax_id for v in vendors}
    distractors: list[Vendor] = []
    target = len(vendors) + n_random
    while len(distractors) < target:
        if candidates:
            name, currency, address = candidates.pop(0)
        else:
            currency = rng.choice(CURRENCIES)
            fake = seeded_faker(currency=currency, rng=rng)
            name, address = fake.company(), two_lines(fake.address())
        if name in names:
            continue
        while (tax_id := random_tax_id(currency=currency, rng=rng)) in tax_ids:
            pass
        names.add(name)
        tax_ids.add(tax_id)
        distractors.append(
            Vendor(
                vendor_id=f"V{len(vendors) + len(distractors):04d}",
                name=name,
                address=address,
                tax_id=tax_id,
                currency=currency,
                locale=CURRENCY_LOCALE[currency],
                invoice_pattern="",
                po_style="",
                order_ref_pattern="",
            )
        )
    return distractors


def seeded_faker(currency: str, rng: random.Random) -> Faker:
    """A Faker for the currency's locale, seeded from `rng` so runs repeat."""
    fake = Faker(CURRENCY_LOCALE[currency])
    fake.seed_instance(rng.getrandbits(32))
    return fake


def near_duplicate(name: str, rng: random.Random) -> str:
    """The name with a word added before its legal suffix: "Acme Ltd" -> "Acme Group Ltd"."""
    words = name.replace(",", "").split()
    infix = rng.choice(NAME_INFIXES)
    if len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        return " ".join([*words[:-1], infix, words[-1]])
    return f"{name} {infix}"


def random_tax_id(currency: str, rng: random.Random) -> str:
    """A US EIN, a UK VAT number or an EU VAT number, by the vendor's currency."""

    def digits(k: int) -> str:
        return "".join(rng.choice("0123456789") for _ in range(k))

    if currency == "USD":
        return f"{digits(2)}-{digits(7)}"
    if currency == "GBP":
        return f"GB{digits(9)}"
    return f"{rng.choice(['DE', 'NL', 'FR', 'IE'])}{digits(9)}"


def two_lines(address: str) -> str:
    """Faker's address as street, then the rest on one line, to fit the invoice header."""
    parts = [p.strip() for line in address.split("\n") for p in line.split(", ") if p.strip()]
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]}\n{', '.join(parts[1:])}"
