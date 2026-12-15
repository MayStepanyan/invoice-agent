"""A PDF as words with boxes: the text layer for digital pages, Tesseract for scanned ones."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageFilter, ImageMath
from pydantic import BaseModel, ConfigDict, Field

from invoice_agent.domain.invoice import Box

PO_WHITELIST = "PO-#:0123456789 "

_OCR_DPI = 300
_FLATTEN_BLUR = 40  # px at _OCR_DPI; well above a glyph, so the blur keeps the background only
# The API scales images down to about 1568 px on the long edge; an A4 page at 130 DPI is just under.
_LLM_IMAGE_DPI = 130
# Below these, a text layer is missing or junk: an invoice page has a few dozen characters at least,
# and real text, even full of amounts and codes, is mostly letters and digits.
_MIN_TEXT_CHARS = 20
_MIN_ALNUM_SHARE = 0.5
_REREAD_DPI = 600
_REREAD_PAD = 4.0  # points around the box, so OCR sees whole glyphs


class TextSource(StrEnum):
    """Where a page's words came from."""

    TEXT_LAYER = "text_layer"
    OCR = "ocr"


class Word(BaseModel):
    """One word with its box on the page."""

    model_config = ConfigDict(frozen=True)

    text: str
    bbox: Box
    confidence: float  # 0..1; text-layer words are 1.0
    line: tuple[int, int]  # (block, line) as the source numbers them; words of one line share it


class Page(BaseModel):
    """One page's words, plus the image the model calls see."""

    number: int  # 1-based
    width: float
    height: float
    source: TextSource
    words: list[Word]
    image: bytes = Field(repr=False, exclude=True)  # PNG at _LLM_IMAGE_DPI

    @property
    def text(self) -> str:
        """Words joined line by line, in reading order."""
        lines: dict[tuple[int, int], list[str]] = {}
        for word in self.words:
            lines.setdefault(word.line, []).append(word.text)
        return "\n".join(" ".join(words) for words in lines.values())


class Document(BaseModel):
    """A PDF as pages of words."""

    path: Path
    pages: list[Page]

    @property
    def text(self) -> str:
        """All pages' text, each under a page header."""
        return "\n\n".join(f"--- page {p.number} ---\n{p.text}" for p in self.pages)

    @property
    def scanned_pages(self) -> list[int]:
        """Numbers of the pages read by OCR."""
        return [p.number for p in self.pages if p.source is TextSource.OCR]


def load_document(path: str | Path) -> Document:
    """Every page's words and image. Pages without a usable text layer are OCRed."""
    path = Path(path)
    with pymupdf.open(path) as pdf:
        pages = [_load_page(page) for page in pdf]
    return Document(path=path, pages=pages)


def reread_region(path: str | Path, page_number: int, bbox: Box, whitelist: str = PO_WHITELIST) -> str:
    """OCR one line again: upscaled crop, single-line mode, restricted characters.

    For a scanned PO number that matched nothing; page-wide OCR misreads digits that this recovers.
    """
    x0, y0, x1, y1 = bbox
    pad = _REREAD_PAD
    with pymupdf.open(path) as pdf:
        page = pdf[page_number - 1]
        clip = pymupdf.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad) & page.rect
        pixmap = page.get_pixmap(dpi=_REREAD_DPI, clip=clip, colorspace=pymupdf.csGRAY)
    image = _flatten(Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples))
    config = f"--psm 7 -c tessedit_char_whitelist={whitelist.replace(' ', '')}"
    return pytesseract.image_to_string(image, config=config).strip()


def _load_page(page: pymupdf.Page) -> Page:
    words = _text_layer_words(page)
    source = TextSource.TEXT_LAYER
    if _is_scanned(words):
        words = _ocr_words(_render(page, dpi=_OCR_DPI), scale=72 / _OCR_DPI)
        source = TextSource.OCR
    return Page(
        number=page.number + 1,
        width=page.rect.width,
        height=page.rect.height,
        source=source,
        words=words,
        image=page.get_pixmap(dpi=_LLM_IMAGE_DPI).tobytes("png"),
    )


def _text_layer_words(page: pymupdf.Page) -> list[Word]:
    return [
        Word(text=text, bbox=(x0, y0, x1, y1), confidence=1.0, line=(block, line))
        for x0, y0, x1, y1, text, block, line, _ in page.get_text("words", sort=True)
    ]


def _is_scanned(words: list[Word]) -> bool:
    """True when the page needs OCR: no text layer, or one too garbled to trust.

    A scan that went through bad OCR before it reached us can carry junk text over the image.
    """
    text = "".join(w.text for w in words)
    if len(text) < _MIN_TEXT_CHARS:
        return True
    return sum(c.isalnum() for c in text) / len(text) < _MIN_ALNUM_SHARE


def _render(page: pymupdf.Page, dpi: int) -> Image.Image:
    """The page as a greyscale image, for OCR."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def _flatten(image: Image.Image) -> Image.Image:
    """Divide out the scan's uneven lighting.

    Tesseract's global threshold otherwise drops text on a shaded patch (a grey box under a darkened
    corner lost a whole column on one generated scan).
    """
    background = image.filter(ImageFilter.GaussianBlur(_FLATTEN_BLUR))
    return ImageMath.lambda_eval(
        lambda a: a["convert"](a["min"](a["image"] * 255 / (a["background"] + 1), 255), "L"),
        image=image,
        background=background,
    )


def _ocr_words(image: Image.Image, scale: float) -> list[Word]:
    """Tesseract words, boxes scaled by `scale` (pixels to PDF points), confidence in 0..1.

    Drops Tesseract's empty entries and its confidence -1 rows; they are layout, not words.
    """
    data = pytesseract.image_to_data(_flatten(image), output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        confidence = float(data["conf"][i])
        if not text.strip() or confidence < 0:
            continue
        x, y = data["left"][i], data["top"][i]
        w, h = data["width"][i], data["height"][i]
        words.append(
            Word(
                text=text.strip(),
                bbox=(x * scale, y * scale, (x + w) * scale, (y + h) * scale),
                confidence=confidence / 100,
                # Tesseract restarts line numbers in every paragraph.
                line=(
                    data["block_num"][i],
                    data["par_num"][i] * 1000 + data["line_num"][i],
                ),
            )
        )
    return words
