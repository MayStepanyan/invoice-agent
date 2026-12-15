from decimal import Decimal
from pathlib import Path

from invoice_agent.reading.document import Document
from invoice_agent.reading.llm import Citation, Citations, NumberedWords, RawFields
from invoice_agent.reading.locate import LocateMethod
from invoice_agent.reading.reader import InvoiceReader

GOOD = RawFields(
    po_number="PO 551203",
    invoice_number="INV-004217",
    vendor_name="Acme Industrial Supply Ltd",
    currency="£",
    total_amount="1,440.00",
)


def ids_of(numbered: NumberedWords, document: Document, *texts: str) -> list[int]:
    """Numbers of the first words with these texts, like a locate call that gets it right."""
    out = []
    for text in texts:
        out.append(next(n for n, (page, i) in numbered.words.items() if document.pages[page - 1].words[i].text == text))
    return out


class Fake:
    """Reads `fields`; cites the words in `cite` (field -> word texts), nothing for other fields."""

    def __init__(self, fields: RawFields, cite: dict[str, tuple[str, ...]]) -> None:
        self.fields, self.cite = fields, cite
        self.located = False

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        return self.fields

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        self.located = True
        return Citations(
            citations=[Citation(field=f, word_ids=ids_of(numbered, document, *t)) for f, t in self.cite.items()]  # type: ignore[arg-type]
        )


ALL_CITED = {
    "po_number": ("PO", "551203"),
    "invoice_number": ("INV-004217",),
    "vendor_name": ("Acme", "Industrial", "Supply", "Ltd"),
    "currency": ("£1,440.00",),
    "total_amount": ("£1,440.00",),
}


def test_digital_invoice(digital_pdf: Path) -> None:
    result = InvoiceReader(Fake(GOOD, ALL_CITED)).extract(digital_pdf)
    assert result.errors == []
    invoice = result.invoice
    assert invoice is not None
    assert invoice.po_number is not None and invoice.po_number.value == "PO-551203"
    assert invoice.currency.value == "GBP"
    assert invoice.total_amount.value == Decimal("1440.00")
    total = invoice.total_amount
    assert total.page == 1 and total.bbox is not None
    assert 300 < total.bbox[1] < 345  # the Total row, not Subtotal
    assert total.confidence == 1.0
    assert result.extraction.locations["total_amount"] is not None
    assert result.extraction.locations["total_amount"].method is LocateMethod.CITED


def test_uncited_field_falls_back_to_search(digital_pdf: Path) -> None:
    cite = {k: v for k, v in ALL_CITED.items() if k != "invoice_number"}
    result = InvoiceReader(Fake(GOOD, cite)).extract(digital_pdf)
    location = result.extraction.locations["invoice_number"]
    assert location is not None and location.method is LocateMethod.SEARCHED
    assert result.invoice is not None
    assert result.invoice.invoice_number.bbox == location.bbox


def test_citing_the_wrong_words_lowers_confidence(digital_pdf: Path) -> None:
    cite = ALL_CITED | {"total_amount": ("1,200.00",)}  # the subtotal
    result = InvoiceReader(Fake(GOOD, cite)).extract(digital_pdf)
    assert result.invoice is not None
    assert result.invoice.total_amount.confidence < 0.5


def test_no_po_printed(digital_pdf: Path) -> None:
    result = InvoiceReader(Fake(GOOD.model_copy(update={"po_number": None}), ALL_CITED)).extract(digital_pdf)
    assert result.invoice is not None
    assert result.invoice.po_number is None


def test_unparsable_total_is_an_error(digital_pdf: Path) -> None:
    result = InvoiceReader(Fake(GOOD.model_copy(update={"total_amount": "n/a"}), ALL_CITED)).extract(digital_pdf)
    assert result.invoice is None
    assert any(e.startswith("total_amount") for e in result.errors)


def test_value_not_on_page_has_low_confidence(digital_pdf: Path) -> None:
    cite = {k: v for k, v in ALL_CITED.items() if k != "invoice_number"}
    result = InvoiceReader(Fake(GOOD.model_copy(update={"invoice_number": "INV-999999"}), cite)).extract(digital_pdf)
    assert result.invoice is not None
    assert result.invoice.invoice_number.bbox is None
    assert result.invoice.invoice_number.confidence < 0.5


def test_missing_required_field_is_an_error(digital_pdf: Path) -> None:
    result = InvoiceReader(Fake(GOOD.model_copy(update={"invoice_number": None}), ALL_CITED)).extract(digital_pdf)
    assert result.invoice is None
    assert any("invoice_number" in e for e in result.errors)


def test_nothing_read_skips_locate(digital_pdf: Path) -> None:
    empty = RawFields(
        po_number=None,
        invoice_number=None,
        vendor_name=None,
        currency=None,
        total_amount=None,
    )
    fake = Fake(empty, {})
    result = InvoiceReader(fake).extract(digital_pdf)
    assert not fake.located
    assert result.invoice is None
