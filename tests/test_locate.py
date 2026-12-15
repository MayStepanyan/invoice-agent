import pytest
from conftest import one_page, word

from invoice_agent.reading.document import TextSource
from invoice_agent.reading.llm import number_words
from invoice_agent.reading.locate import (
    FIELD_LABELS,
    LocateMethod,
    Location,
    _same_text,
    field_confidence,
    from_citation,
    search_field,
)

DOC = one_page(
    [
        word("Acme", (60, 110, 95, 122), (0, 0)),
        word("Industrial", (98, 110, 160, 122), (0, 0)),
        word("Supply", (163, 110, 205, 122), (0, 0)),
        word("Ltd", (208, 110, 230, 122), (0, 0)),
        word("PO", (360, 130, 380, 142), (1, 0)),
        word("Number:", (383, 130, 430, 142), (1, 0)),
        word("PO", (433, 130, 453, 142), (1, 0)),
        word("551203", (456, 130, 500, 142), (1, 0), confidence=0.41),
        word("Invoice", (360, 110, 405, 122), (2, 0)),
        word("No.:", (408, 110, 432, 122), (2, 0)),
        word("INV-004217", (435, 110, 510, 122), (2, 0)),
        word("Subtotal:", (360, 290, 420, 302), (3, 0)),
        word("1,440.00", (480, 290, 530, 302), (3, 0)),
        word("Total:", (360, 330, 400, 342), (4, 0)),
        word("£1,440.00", (474, 330, 530, 342), (4, 0)),
    ]
)
NUMBERED = number_words(DOC)  # word i in DOC is number i + 1


def test_citation_gives_union_box_and_weakest_word() -> None:
    location = from_citation([7, 8], NUMBERED, DOC, "PO-551203")
    assert location is not None
    assert location.page == 1
    assert location.bbox == (433, 130, 500, 142)
    assert location.word_confidence == 0.41
    assert location.method is LocateMethod.CITED
    assert location.matches


@pytest.mark.parametrize("ids", [[], [99], [7, 99]])
def test_unusable_citation_is_none(ids: list[int]) -> None:
    assert from_citation(ids, NUMBERED, DOC, "PO-551203") is None


@pytest.mark.parametrize(
    ("printed", "read", "same"),
    [
        ("4,622.08", "4622.08", True),
        ("£1,440.00", "1,440.00", True),
        ("£", "£", True),
        ("PO 551203", "PO-551203", True),
        ("PO551203", "PO 551203", True),
        ("Acme Industrial Supply Ltd", "acme industrial supply ltd", True),
        ("4,622.08", "4,622.03", False),
        ("Subtotal: 1,440.00", "1,440.00", False),
        ("INV-004217", "INV-004218", False),
        ("Acme Ltd", "Acme Group Ltd", False),
    ],
)
def test_same_text(printed: str, read: str, same: bool) -> None:
    assert _same_text(printed, read) is same


def test_cited_wrong_words_do_not_match() -> None:
    location = from_citation([13], NUMBERED, DOC, "1,450.00")
    assert location is not None
    assert not location.matches


def test_search_single_word() -> None:
    location = search_field("INV-004217", DOC)
    assert location is not None
    assert location.bbox == (435, 110, 510, 122)
    assert location.method is LocateMethod.SEARCHED
    assert location.matches


def test_search_words_on_one_line_give_their_union() -> None:
    location = search_field("Acme Industrial Supply Ltd", DOC)
    assert location is not None
    assert location.bbox == (60, 110, 230, 122)


def test_search_ignores_separators() -> None:
    location = search_field("PO-551203", DOC)
    assert location is not None
    assert location.bbox == (433, 130, 500, 142)
    assert location.word_confidence == 0.41


def test_search_label_picks_total_not_subtotal() -> None:
    for text in ("1,440.00", "1440.00"):
        location = search_field(text, DOC, FIELD_LABELS["total_amount"])
        assert location is not None
        x0, y0, x1, y1 = location.bbox
        assert (y0, x1, y1) == (330, 530, 342), text  # the Total row; x0 may exclude the glued "£"
        assert 474 <= x0 < 481, text


def test_search_not_found() -> None:
    assert search_field("INV-999999", DOC) is None


def test_search_stays_on_one_line() -> None:
    assert search_field("Ltd PO", DOC) is None


def test_ocr_confidence_carries_through_search() -> None:
    doc = one_page(
        [
            word("PO", (0, 0, 10, 10), (0, 0), 0.95),
            word("551203", (12, 0, 40, 10), (0, 0), 0.41),
        ],
        TextSource.OCR,
    )
    location = search_field("PO 551203", doc)
    assert location is not None
    assert location.word_confidence == 0.41


def loc(method: LocateMethod, matches: bool = True, confidence: float = 1.0) -> Location:
    return Location(
        page=1,
        bbox=(0, 0, 1, 1),
        word_confidence=confidence,
        method=method,
        matches=matches,
    )


def test_field_confidence() -> None:
    cited = loc(LocateMethod.CITED)
    assert field_confidence(cited, parsed=True) == 1.0
    assert field_confidence(loc(LocateMethod.CITED, confidence=0.5), parsed=True) < 1.0
    assert field_confidence(loc(LocateMethod.SEARCHED), parsed=True) < field_confidence(cited, parsed=True)
    assert field_confidence(loc(LocateMethod.CITED, matches=False), parsed=True) < 0.5
    assert field_confidence(None, parsed=True) < 0.5
    assert field_confidence(cited, parsed=False) < 0.5
    for location in (
        cited,
        loc(LocateMethod.SEARCHED, confidence=0.3),
        loc(LocateMethod.CITED, matches=False),
        None,
    ):
        for parsed in (True, False):
            assert 0 <= field_confidence(location, parsed) <= 1


def test_glued_symbol_is_cut_from_the_box() -> None:
    location = search_field("£", DOC)
    assert location is not None
    x0, _, x1, _ = location.bbox
    assert x0 == 474 and x1 < 481
