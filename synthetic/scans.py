"""Scanned PDFs: page images wrapped into image-only PDFs, with field boxes in that PDF's points.

Each scan draws a severity. Geometric ops compose into one homography that also maps the field
boxes, so the labels stay exact however bad the page looks.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from formfill import DocumentTruth
from formfill.augment import rasterize_page, transform_rect
from formfill.augment.augmentation import encode_jpeg
from formfill.augment.geometry import (
    perspective,
    rotation_about,
    scaling,
    transform_points,
    translation,
)

Box = tuple[float, float, float, float]  # x0, y0, x1, y1

SEVERITIES = ("clean", "mild", "bad", "awful")
# Severities in a deck of 20 per vendor, so even a small set gets the mix; awful only for test vendors.
SEVERITY_DECK = {"held_out": (4, 6, 6, 4), "seen": (5, 8, 7, 0)}
PAPER = 248


@dataclass
class Degradation:
    """How one page was scanned; ops left at their defaults were not applied."""

    severity: str = "clean"
    raster_dpi: int = 200  # the scanner's real resolution
    dpi: int = 200  # the image is resized to this, as low-resolution scans are upsampled for the PDF
    rotation_deg: float = 0.0
    corner_shifts: list[tuple[float, float]] | None = None  # fraction of the page size, TL TR BR BL
    fade: float = 0.0  # share of ink contrast lost
    shadow_band: dict[str, float] | None = None
    crease: dict[str, float] | None = None
    blur_sigma: float = 0.0
    speckle: float = 0.0  # share of pixels flipped to black or white
    noise_sigma: float = 0.0
    binarize: bool = False  # fax-like black and white
    jpeg_quality: int = 92

    def to_json(self) -> dict[str, Any]:
        """Severity and the ops actually applied."""
        defaults = Degradation()
        ops = {k: v for k, v in asdict(self).items() if k != "severity" and v != getattr(defaults, k)}
        return {"severity": self.severity, "ops": ops}

    @classmethod
    def sample(cls, severity: str, rng: random.Random) -> Degradation:
        """Random scan damage for one severity tier."""
        d = cls(severity=severity)
        if severity == "clean":
            d.raster_dpi = d.dpi = rng.randint(200, 300)
            d.jpeg_quality = rng.randint(85, 95)
            return d
        if severity == "mild":
            d.raster_dpi = d.dpi = rng.randint(150, 300)
            d.rotation_deg = round(rng.uniform(-1.5, 1.5), 2)
            d.blur_sigma = round(rng.uniform(0.3, 0.8), 2) if rng.random() < 0.4 else 0.0
            d.noise_sigma = round(rng.uniform(2, 6), 1) if rng.random() < 0.4 else 0.0
            d.fade = round(rng.uniform(0.05, 0.2), 2) if rng.random() < 0.3 else 0.0
            d.jpeg_quality = rng.randint(55, 90)
            return d
        awful = severity == "awful"
        d.raster_dpi = rng.randint(100, 125) if awful else rng.randint(110, 150)
        d.dpi = rng.randint(200, 250)
        d.rotation_deg = round(rng.choice([-1, 1]) * (rng.uniform(3, 6) if awful else rng.uniform(2, 4)), 2)
        if rng.random() < (0.8 if awful else 0.5):
            reach = 0.03 if awful else 0.015
            d.corner_shifts = [
                (round(rng.uniform(-reach, reach), 4), round(rng.uniform(-reach, reach), 4)) for _ in range(4)
            ]
        d.fade = round(rng.uniform(0.35, 0.6) if awful else rng.uniform(0.15, 0.4), 2)
        if rng.random() < (0.7 if awful else 0.4):
            d.shadow_band = {
                "angle_deg": round(rng.uniform(0, 180), 1),
                "offset": round(rng.uniform(-0.4, 0.4), 3),
                "width": round(rng.uniform(0.08, 0.25), 3),
                "strength": round(rng.uniform(0.3, 0.55) if awful else rng.uniform(0.15, 0.35), 3),
            }
        if rng.random() < (0.6 if awful else 0.25):
            d.crease = {"angle_deg": round(rng.uniform(-8, 8), 1), "offset": round(rng.uniform(0.25, 0.75), 3)}
        d.blur_sigma = round(rng.uniform(0.8, 1.6) if awful else rng.uniform(0.4, 1.0), 2)
        d.speckle = round(rng.uniform(0.004, 0.015) if awful else rng.uniform(0.0, 0.004), 4)
        d.noise_sigma = round(rng.uniform(6, 14) if awful else rng.uniform(3, 9), 1)
        d.binarize = awful and rng.random() < 0.4
        d.jpeg_quality = rng.randint(15, 25) if awful else rng.randint(25, 40)
        return d

    def matrix(self, width: float, height: float) -> tuple[np.ndarray, tuple[int, int]]:
        """Homography from PDF points to output pixels, and the output size that holds the whole page."""
        page_px = scaling(self.dpi / 72)
        w, h = width * self.dpi / 72, height * self.dpi / 72
        warp = rotation_about(self.rotation_deg, (w / 2, h / 2))
        if self.corner_shifts:
            shifts = [(dx * w, dy * h) for dx, dy in self.corner_shifts]
            warp = perspective(w, h, shifts) @ warp
        corners = transform_points(warp, [(0, 0), (w, 0), (w, h), (0, h)])
        margin = 0.02 * max(w, h)
        x0, y0 = min(x for x, _ in corners), min(y for _, y in corners)
        x1, y1 = max(x for x, _ in corners), max(y for _, y in corners)
        shift = translation(margin - x0, margin - y0)
        size = (math.ceil(x1 - x0 + 2 * margin), math.ceil(y1 - y0 + 2 * margin))
        return shift @ warp @ page_px, size

    def apply(self, page: pymupdf.Page, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """The scanned page image (RGB) and the homography from PDF points to its pixels."""
        rng = np.random.default_rng(seed)
        matrix, size = self.matrix(page.rect.width, page.rect.height)
        image = rasterize_page(page, self.raster_dpi)
        # Resample from the low-resolution raster: the detail lost at raster_dpi stays lost.
        from_raster = matrix @ np.linalg.inv(scaling(self.raster_dpi / 72))
        out = cv2.warpPerspective(
            image,
            from_raster,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(PAPER, PAPER, PAPER),
        )
        gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self.fade:
            gray = 255 - (255 - gray) * (1 - self.fade)
        if self.shadow_band:
            gray *= self._band(size, **self.shadow_band)
        if self.crease:
            gray = self._crease(gray, rng, **self.crease)
        if self.blur_sigma:
            gray = cv2.GaussianBlur(gray, (0, 0), self.blur_sigma)
        if self.noise_sigma:
            gray += rng.normal(0, self.noise_sigma, gray.shape)
        if self.binarize:
            block = (self.dpi // 4) | 1
            gray = cv2.adaptiveThreshold(
                np.clip(gray, 0, 255).astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 12
            ).astype(np.float32)
        if self.speckle:
            flips = rng.random(gray.shape)
            gray[flips < self.speckle / 2] = 0
            gray[flips > 1 - self.speckle / 2] = 255
        gray = np.clip(gray, 0, 255).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2), matrix

    @staticmethod
    def _band(size: tuple[int, int], angle_deg: float, offset: float, width: float, strength: float) -> np.ndarray:
        """A soft dark band across the page, as from a book spine or a lid left open."""
        xs, ys = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
        angle = math.radians(angle_deg)
        distance = xs * math.cos(angle) + ys * math.sin(angle) - offset
        return (1 - strength * np.exp(-((distance / width) ** 2))).astype(np.float32)

    @staticmethod
    def _crease(gray: np.ndarray, rng: np.random.Generator, angle_deg: float, offset: float) -> np.ndarray:
        """A fold: a thin dark line with a lighter edge, roughly horizontal."""
        height, width = gray.shape
        y = offset * height
        slope = math.tan(math.radians(angle_deg))
        x0, x1 = 0, width
        y0, y1 = y - slope * width / 2, y + slope * width / 2
        line = np.zeros_like(gray)
        cv2.line(line, (x0, int(y0)), (x1, int(y1)), 1.0, thickness=max(2, width // 600))
        light = np.zeros_like(gray)
        cv2.line(light, (x0, int(y0) + 4), (x1, int(y1) + 4), 1.0, thickness=max(3, width // 400))
        darkness = float(rng.uniform(70, 130))
        return gray - darkness * cv2.GaussianBlur(line, (0, 0), 1.2) + 25 * cv2.GaussianBlur(light, (0, 0), 2)


def deal_severities(n: int, held_out: bool, rng: random.Random) -> list[str]:
    """`n` severities dealt from shuffled decks."""
    deck = [
        s for s, k in zip(SEVERITIES, SEVERITY_DECK["held_out" if held_out else "seen"], strict=True) for _ in range(k)
    ]
    dealt: list[str] = []
    while len(dealt) < n:
        dealt += rng.sample(deck, len(deck))
    return dealt[:n]


@dataclass(frozen=True)
class ScanPage:
    """One degraded page image."""

    jpeg: bytes
    width: int
    height: int
    dpi: int


@dataclass(frozen=True)
class Scan:
    """A scanned document: its pages, and each field's box in image pixels by field name."""

    pages: list[ScanPage]
    boxes_px: dict[str, Box]
    degradation: dict[str, Any] = field(default_factory=dict)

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


def scan(truth: DocumentTruth, digital_pdf: Path, severity: str, seed: int) -> Scan:
    """Scan the digital PDF at `severity`; every page draws its own ops from `seed`."""
    rng = random.Random(seed)
    pages: list[ScanPage] = []
    boxes: dict[str, Box] = {}
    applied = []
    with pymupdf.open(digital_pdf) as doc:
        for page in truth.pages:
            degradation = Degradation.sample(severity, rng)
            image, matrix = degradation.apply(doc[page.number - 1], rng.getrandbits(32))
            height, width = image.shape[:2]
            pages.append(ScanPage(encode_jpeg(image, degradation.jpeg_quality), width, height, degradation.dpi))
            applied.append(degradation.to_json()["ops"])
            for f in truth.fields:
                if f.page == page.number and f.bbox_pdf is not None:
                    _, boxes[f.name] = transform_rect(matrix, f.bbox_pdf, (width, height))
    return Scan(pages=pages, boxes_px=boxes, degradation={"severity": severity, "pages": applied})
