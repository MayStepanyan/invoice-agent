"""Scanned PDFs: page images wrapped into image-only PDFs, with field boxes in that PDF's points."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from formfill import DocumentTruth
from formfill.augment import Augmentation, rasterize_page, transform_rect
from formfill.augment.augmentation import DPI_RANGE, encode_jpeg
from formfill.augment.geometry import scaling

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass(frozen=True)
class ScanPage:
    jpeg: bytes
    width: int
    height: int
    dpi: int


@dataclass(frozen=True)
class Scan:
    """A scanned document: its pages, and each field's box in image pixels by field name."""

    pages: list[ScanPage]
    boxes_px: dict[str, Box]

    def write_pdf(self, path: Path) -> None:
        """An image-only PDF, each page sized so the image keeps its scan DPI."""
        with pymupdf.open() as pdf:
            for page in self.pages:
                points_per_px = 72 / page.dpi
                new = pdf.new_page(width=page.width * points_per_px, height=page.height * points_per_px)
                new.insert_image(new.rect, stream=page.jpeg)
            pdf.save(path, garbage=3, deflate=True)

    def box_pt(self, name: str, page: int) -> Box | None:
        """The field's box in the scanned PDF's points (top-left origin)."""
        box = self.boxes_px.get(name)
        if box is None:
            return None
        points_per_px = 72 / self.pages[page - 1].dpi
        return tuple(round(v * points_per_px, 2) for v in box)  # type: ignore[return-value]


def from_filled(truth: DocumentTruth, filled_dir: Path) -> Scan:
    """The scan formfill already rendered: its page images and the boxes it computed."""
    pages = []
    for page in truth.pages:
        assert page.image is not None, "fill with images=True"
        jpeg = (filled_dir / page.image.path).read_bytes()
        pages.append(ScanPage(jpeg=jpeg, width=page.image.width, height=page.image.height, dpi=page.image.dpi))
    boxes = {f.name: f.bbox_img for f in truth.fields if f.bbox_img is not None}
    return Scan(pages=pages, boxes_px=boxes)


def rescan(truth: DocumentTruth, digital_pdf: Path, seed: int) -> Scan:
    """The same document scanned again with a different augmentation, as a resubmitted duplicate."""
    rng = random.Random(seed)
    pages: list[ScanPage] = []
    boxes: dict[str, Box] = {}
    with pymupdf.open(digital_pdf) as doc:
        for page in truth.pages:
            dpi = rng.randint(*DPI_RANGE)
            image = rasterize_page(doc[page.number - 1], dpi)
            augmentation = Augmentation.sample(rng, image.shape[1], image.shape[0])
            image, warp = augmentation.apply(image, rng.getrandbits(32))
            matrix = warp @ scaling(dpi / 72)
            height, width = image.shape[:2]
            pages.append(
                ScanPage(jpeg=encode_jpeg(image, augmentation.jpeg_quality), width=width, height=height, dpi=dpi)
            )
            for field in truth.fields:
                if field.page == page.number and field.bbox_pdf is not None:
                    _, boxes[field.name] = transform_rect(matrix, field.bbox_pdf, (width, height))
    return Scan(pages=pages, boxes_px=boxes)
