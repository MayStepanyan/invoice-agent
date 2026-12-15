from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf
import pytest

from invoice_agent.domain.invoice import Box
from invoice_agent.reading.document import Document, Page, TextSource, Word

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")

# (x, baseline y, text) in PDF points on an A4 page
INVOICE_LINES = [
    (60, 80, "INVOICE"),
    (60, 120, "Acme Industrial Supply Ltd"),
    (60, 140, "12 Mill Lane, Leeds LS1 4AB"),
    (360, 120, "Invoice No.: INV-004217"),
    (360, 140, "PO Number: PO 551203"),
    (360, 160, "Date: 03/11/2026"),
    (360, 300, "Subtotal: 1,200.00"),
    (360, 320, "VAT 20%: 240.00"),
    (360, 340, "Total: £1,440.00"),
]


def write_digital(path: Path, lines: list[tuple[float, float, str]] = INVOICE_LINES) -> Path:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        for x, y, text in lines:
            page.insert_text((x, y), text, fontsize=13, fontname="helv")
        pdf.save(path)
    return path


def write_scanned(path: Path, source: Path, dpi: int = 200, junk_text: str | None = None) -> Path:
    """An image-only copy of `source`; `junk_text` adds an invisible garbled text layer over it."""
    with pymupdf.open(source) as src, pymupdf.open() as pdf:
        for page in src:
            image = page.get_pixmap(dpi=dpi)
            new = pdf.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, pixmap=image)
            if junk_text:
                new.insert_text((60, 200), junk_text, fontsize=11, render_mode=3)
        pdf.save(path)
    return path


@pytest.fixture
def digital_pdf(tmp_path: Path) -> Path:
    return write_digital(tmp_path / "digital.pdf")


@pytest.fixture
def scanned_pdf(tmp_path: Path, digital_pdf: Path) -> Path:
    return write_scanned(tmp_path / "scanned.pdf", digital_pdf)


@pytest.fixture
def garbled_pdf(tmp_path: Path, digital_pdf: Path) -> Path:
    return write_scanned(tmp_path / "garbled.pdf", digital_pdf, junk_text="~|#@ ;;^ %$}{ ]]~ @@| ^^% ~~")


def word(text: str, bbox: Box, line: tuple[int, int], confidence: float = 1.0) -> Word:
    return Word(text=text, bbox=bbox, confidence=confidence, line=line)


def one_page(words: list[Word], source: TextSource = TextSource.TEXT_LAYER) -> Document:
    page = Page(
        number=1,
        width=595,
        height=842,
        source=source,
        words=words,
        image=b"\x89PNG fake",
    )
    return Document(path=Path("test.pdf"), pages=[page])
