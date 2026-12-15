"""Rewrite one field's printed text in a filled PDF, for typos formfill's patterns cannot draw."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from formfill import FieldTruth

Box = tuple[float, float, float, float]


def drawing_font(
    doc: pymupdf.Document, page: pymupdf.Page, f: FieldTruth, text: str
) -> tuple[str, bytes | None, pymupdf.Font]:
    """The font formfill embedded for the field when it has every glyph of `text`, else Helvetica."""
    for xref, _, _, basefont, *_ in page.get_fonts():
        if basefont == f.font and (buffer := doc.extract_font(xref)[3]):
            font = pymupdf.Font(fontbuffer=buffer)
            if all(font.has_glyph(ord(c)) for c in text if not c.isspace()):
                return "reprint", buffer, font
    return "helv", None, pymupdf.Font("helv")


def reprint(pdf: Path, f: FieldTruth, text: str) -> Box:
    """Replace the field's ink with `text` at the same baseline, size and colour; returns the new ink box."""
    with pymupdf.open(pdf) as doc:
        page = doc[f.page - 1]
        assert f.bbox_pdf is not None
        old = pymupdf.Rect(f.bbox_pdf)
        spans = [
            s
            for b in page.get_text("dict", clip=old)["blocks"]
            for line in b.get("lines", [])
            for s in line["spans"]
            if s["text"].strip()
        ]
        assert spans, f"no text in {f.name}'s box"
        span = spans[0]
        size, color = span["size"], pymupdf.sRGB_to_pdf(span["color"])
        fontname, buffer, font = drawing_font(doc, page, f, text)
        # Shrunk a little so the redaction cannot catch a neighbour's glyphs.
        page.add_redact_annot(old + (0.3, 0.3, -0.3, -0.3))
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        if buffer:  # after the redaction, which drops font resources it finds unused
            page.insert_font(fontname=fontname, fontbuffer=buffer)
        page.insert_text(span["origin"], text, fontname=fontname, fontsize=size, color=color)
        x, y = span["origin"]
        drawn = pymupdf.Rect(
            x, y - font.ascender * size, x + font.text_length(text, fontsize=size), y - font.descender * size
        )
        # The words read back, as formfill measures boxes, so reprinted and untouched fields agree.
        words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
        words = [w for w in words if w.intersects(drawn) and w.x0 >= x - 0.5]
        box = drawn
        if words:
            box = words[0]
            for word in words[1:]:
                box |= word
        data = doc.tobytes(garbage=3, deflate=True)
    pdf.write_bytes(data)
    return tuple(round(v, 2) for v in box)  # type: ignore[return-value]
