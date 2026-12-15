import pytest

from invoice_agent.purchasing.models import Vendor
from invoice_agent.purchasing.vendors import FuzzyVendorIndex, VendorCandidate, VendorMatch, VendorMatcher, name_key


def vendors(*names: str) -> list[Vendor]:
    return [Vendor(vendor_id=f"V{i}", name=n, currency="GBP") for i, n in enumerate(names, 1)]


class Ranked:
    """An index that returns fixed scores, to test the matcher's limits exactly."""

    def __init__(self, *scores: float) -> None:
        self.hits = [VendorCandidate(vendor_id=f"V{i}", name=f"N{i}", score=s) for i, s in enumerate(scores)]

    def search(self, name: str, k: int = 3) -> list[VendorCandidate]:
        return self.hits[:k]


def test_name_key_folds_spelled_suffixes() -> None:
    assert name_key("Acme Limited") == name_key("ACME Ltd.") == "acme ltd"
    assert name_key("Zeta L.L.C.") == "zeta llc"


@pytest.mark.parametrize(
    ("scores", "accepted"),
    [
        ((0.95, 0.90), True),  # margin 0.05
        ((0.95, 0.92), False),  # margin 0.03 < MIN_MARGIN
        ((0.89,), False),  # below MIN_SCORE, no rival
        ((0.90,), True),  # MIN_SCORE inclusive
    ],
)
def test_match_needs_score_and_margin(scores: tuple[float, ...], accepted: bool) -> None:
    match = VendorMatcher(Ranked(*scores)).match("x")
    assert (match.vendor is not None) == accepted
    assert len(match.candidates) == len(scores)


def test_match_on_empty_index() -> None:
    assert VendorMatcher(Ranked()).match("x") == VendorMatch(vendor=None, candidates=[])


def test_match_on_vendor_table() -> None:
    table = vendors("Acme Industrial Supply Ltd", "Other Co", "Acme Industrial Supply Group Ltd")
    matcher = VendorMatcher(FuzzyVendorIndex(table))
    assert matcher.match("ACME Industrial Suply Ltd.").vendor.vendor_id == "V1"  # type: ignore[union-attr]
    close_call = matcher.match("Acme Industrial Supply Gp Ltd")  # as close to V1 as to V3
    assert close_call.vendor is None
    assert {c.vendor_id for c in close_call.candidates} >= {"V1", "V3"}


def test_find_vendor_in_page_lines() -> None:
    matcher = VendorMatcher(FuzzyVendorIndex(vendors("Acme Ltd", "Acme Group Ltd", "Zeta Ltd", "Zeta Co")))
    lines = ["INVOICE", "Acme Group Ltd", "12 Mill Lane"]
    assert matcher.find_in_text(lines) == VendorCandidate(vendor_id="V2", name="Acme Group Ltd", score=1.0)
    assert matcher.find_in_text(["Acme Ltd", "Invoice 12"]).vendor_id == "V1"  # type: ignore[union-attr]
    assert matcher.find_in_text(["Zeta Ltd", "Zeta Co"]) is None  # two vendors printed: no guess
    assert matcher.find_in_text(["Harbor Lane Manufacturing"]) is None
