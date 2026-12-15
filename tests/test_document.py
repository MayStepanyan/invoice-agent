from pathlib import Path

from conftest import needs_tesseract

from invoice_agent.reading.document import TextSource, load_document


def find(words: list, text: str):  # type: ignore[no-untyped-def]
    return next(w for w in words if w.text == text)


def test_digital_pdf_uses_text_layer(digital_pdf: Path) -> None:
    document = load_document(digital_pdf)
    (page,) = document.pages
    assert page.source is TextSource.TEXT_LAYER
    assert page.number == 1
    invoice_no = find(page.words, "INV-004217")
    assert invoice_no.confidence == 1.0
    x0, y0, x1, y1 = invoice_no.bbox
    assert 400 < x0 < x1 < 595 and 100 < y0 < y1 < 125  # baseline at y=120, top-left origin
    assert "Total: £1,440.00" in page.text


def test_words_on_one_line_share_line_id(digital_pdf: Path) -> None:
    page = load_document(digital_pdf).pages[0]
    assert find(page.words, "Acme").line == find(page.words, "Ltd").line
    assert find(page.words, "Acme").line != find(page.words, "12").line


@needs_tesseract
def test_scanned_pdf_is_ocred(scanned_pdf: Path, digital_pdf: Path) -> None:
    page = load_document(scanned_pdf).pages[0]
    assert page.source is TextSource.OCR
    assert "INV-004217" in page.text
    ocr = find(page.words, "INV-004217")
    truth = find(load_document(digital_pdf).pages[0].words, "INV-004217")
    # Boxes in PDF points. OCR boxes hug the ink; text-layer boxes span the font's full line height.
    assert abs(ocr.bbox[0] - truth.bbox[0]) < 3 and abs(ocr.bbox[2] - truth.bbox[2]) < 3
    assert truth.bbox[1] - 1 <= ocr.bbox[1] < ocr.bbox[3] <= truth.bbox[3] + 1
    assert all(0 < w.confidence <= 1 for w in page.words)
    assert all(w.text.strip() for w in page.words)


@needs_tesseract
def test_garbled_text_layer_is_treated_as_scan(garbled_pdf: Path) -> None:
    page = load_document(garbled_pdf).pages[0]
    assert page.source is TextSource.OCR
    assert "INV-004217" in page.text


def test_pages_carry_a_png_for_the_model(digital_pdf: Path) -> None:
    image = load_document(digital_pdf).pages[0].image
    assert image.startswith(b"\x89PNG")
