"""Load a PDF into words with boxes: the text layer for digital pages, Tesseract for scanned ones."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageFilter, ImageMath
from pydantic import BaseModel, ConfigDict, Field

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points, top-left origin

OCR_DPI = 300
FLATTEN_BLUR = 40  # px at OCR_DPI; well above a glyph, so the blur keeps the background only
# The API scales images down to about 1568 px on the long edge; an A4 page at 130 DPI is just under.
LLM_IMAGE_DPI = 130
# Below these, a text layer is missing or junk: an invoice page has a few dozen characters at least,
# and real text, even full of amounts and codes, is mostly letters and digits.
MIN_TEXT_CHARS = 20
MIN_ALNUM_SHARE = 0.5


class Source(StrEnum):
    TEXT_LAYER = "text_layer"
    OCR = "ocr"


class Word(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    bbox: Box
    confidence: float  # 0..1; text-layer words are 1.0
    line: tuple[int, int]  # (block, line) as the source numbers them; words of one line share it


class Page(BaseModel):
    number: int  # 1-based
    width: float
    height: float
    source: Source
    words: list[Word]
    image: bytes = Field(repr=False, exclude=True)  # PNG at LLM_IMAGE_DPI, for the model calls

    @property
    def text(self) -> str:
        """Words joined line by line, in reading order."""
        lines: dict[tuple[int, int], list[str]] = {}
        for word in self.words:
            lines.setdefault(word.line, []).append(word.text)
        return "\n".join(" ".join(words) for words in lines.values())


class Document(BaseModel):
    path: Path
    pages: list[Page]

    @property
    def text(self) -> str:
        """All pages' text, each under a page header."""
        return "\n\n".join(f"--- page {p.number} ---\n{p.text}" for p in self.pages)


def load(path: str | Path) -> Document:
    """Every page's words and image. Pages without a usable text layer are OCRed."""
    path = Path(path)
    pages = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            words = text_layer_words(page)
            source = Source.TEXT_LAYER
            if is_scanned(page=page, words=words):
                words = ocr_words(image=render(page=page, dpi=OCR_DPI), scale=72 / OCR_DPI)
                source = Source.OCR
            pages.append(
                Page(
                    number=page.number + 1,
                    width=page.rect.width,
                    height=page.rect.height,
                    source=source,
                    words=words,
                    image=page.get_pixmap(dpi=LLM_IMAGE_DPI).tobytes("png"),
                )
            )
    return Document(path=path, pages=pages)


def text_layer_words(page: pymupdf.Page) -> list[Word]:
    """The PDF's own words, in reading order."""
    return [
        Word(text=text, bbox=(x0, y0, x1, y1), confidence=1.0, line=(block, line))
        for x0, y0, x1, y1, text, block, line, _ in page.get_text("words", sort=True)
    ]


def render(page: pymupdf.Page, dpi: int) -> Image.Image:
    """The page as a greyscale image, for OCR."""
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def flatten(image: Image.Image) -> Image.Image:
    """Divide out the scan's uneven lighting. Tesseract's global threshold otherwise drops text on a
    shaded patch (a grey box under a darkened corner lost a whole column on one generated scan)."""
    background = image.filter(ImageFilter.GaussianBlur(FLATTEN_BLUR))
    return ImageMath.lambda_eval(
        lambda a: a["convert"](a["min"](a["image"] * 255 / (a["background"] + 1), 255), "L"),
        image=image,
        background=background,
    )


def is_scanned(page: pymupdf.Page, words: list[Word]) -> bool:
    """True when the page needs OCR: no text layer, or one too garbled to trust.

    A scan that went through bad OCR before it reached us can carry junk text over the image;
    treat that as scanned too.
    """
    text = "".join(w.text for w in words)
    if len(text) < MIN_TEXT_CHARS:
        return True
    return sum(c.isalnum() for c in text) / len(text) < MIN_ALNUM_SHARE


def ocr_words(image: Image.Image, scale: float) -> list[Word]:
    """Tesseract words with boxes multiplied by `scale` (pixels to PDF points) and confidence in 0..1.

    Drop Tesseract's empty entries and its confidence -1 rows; they are layout, not words.
    """
    data = pytesseract.image_to_data(flatten(image), output_type=pytesseract.Output.DICT)
    words = []
    for i, text in enumerate(data["text"]):
        confidence = float(data["conf"][i])
        if not text.strip() or confidence < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(
            Word(
                text=text.strip(),
                bbox=(x * scale, y * scale, (x + w) * scale, (y + h) * scale),
                confidence=confidence / 100,
                # Tesseract restarts line numbers in every paragraph.
                line=(data["block_num"][i], data["par_num"][i] * 1000 + data["line_num"][i]),
            )
        )
    return words


REREAD_DPI = 600
REREAD_PAD = 4.0  # points around the box, so OCR sees whole glyphs
PO_WHITELIST = "PO-#:0123456789 "


def reread_region(path: str | Path, page_number: int, bbox: Box, whitelist: str = PO_WHITELIST) -> str:
    """OCR one line again: upscaled crop, single-line mode, restricted characters.

    For a scanned PO number that matched nothing; page-wide OCR misreads digits that this recovers.
    """
    x0, y0, x1, y1 = bbox
    with pymupdf.open(path) as pdf:
        page = pdf[page_number - 1]
        clip = pymupdf.Rect(x0 - REREAD_PAD, y0 - REREAD_PAD, x1 + REREAD_PAD, y1 + REREAD_PAD) & page.rect
        pixmap = page.get_pixmap(dpi=REREAD_DPI, clip=clip, colorspace=pymupdf.csGRAY)
    image = flatten(Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples))
    config = f"--psm 7 -c tessedit_char_whitelist={whitelist.replace(' ', '')}"
    return pytesseract.image_to_string(image, config=config).strip()
