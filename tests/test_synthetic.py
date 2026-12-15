"""The generator: policy labels, scan boxes, and ingestion against the generated set (skipped until it has run)."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from conftest import needs_tesseract
from rapidfuzz.distance import Levenshtein

from evals.extraction import FIELDS, same_place
from invoice_agent.reading.document import TextSource, load_document
from invoice_agent.reading.locate import FIELD_LABELS, search_field

pytest.importorskip("formfill", reason="needs the synthetic dependency group")

from synthetic.policy import PO, Bill, decide, printed_po, tolerance, within_tolerance
from synthetic.purchasing import CASES, Invoice, Planter, check_against_policy, is_transposition
from synthetic.vendors import Vendor

DATA = Path(__file__).parents[1] / "data" / "synthetic"
needs_data = pytest.mark.skipif(not (DATA / "labels.jsonl").exists(), reason="no generated data")


def records(kind: str) -> list[dict]:
    rows = [json.loads(line) for line in (DATA / "labels.jsonl").open(encoding="utf-8")]
    return [r for r in rows if r["kind"] == kind]


def located_share(kind: str) -> float:
    hits = total = 0
    for record in records(kind):
        document = load_document(DATA / record["file"])
        assert all(p.source is (TextSource.TEXT_LAYER if kind == "digital" else TextSource.OCR) for p in document.pages)
        found = {}
        for field in sorted(FIELDS, key=lambda f: f != "total_amount"):
            label = record["fields"].get(field)
            if not label or not label["text"]:
                continue
            total += 1
            near = found.get("total_amount") if field == "currency" else None
            location = found[field] = search_field(label["text"], document, FIELD_LABELS[field], near)
            hits += bool(
                location and location.page == label["page"] and same_place(location.bbox, tuple(label["bbox"]))
            )
    return hits / total


@needs_data
def test_digital_fields_are_located() -> None:
    assert located_share("digital") == 1.0


@needs_data
@needs_tesseract
def test_scanned_fields_are_mostly_located() -> None:
    assert located_share("scanned") >= 0.8


# Policy labels


def vendor(vendor_id: str = "V0000", currency: str = "GBP"):

    return Vendor(vendor_id, f"Vendor {vendor_id}", "1 Road", "GB1", currency, "en_GB", "INV{d6}", "PO-{d6}", "")


def invoices(n: int, held_out: bool = False) -> list:

    return [
        Invoice(
            doc_id=f"d{i:03d}",
            vendor=vendor(),
            po_number=f"PO-{100000 + 7919 * i:06d}",
            po_text=f"PO-{100000 + 7919 * i:06d}",
            invoice_number=f"INV{i:06d}",
            total=Decimal("123.45") + i,
            issued_on=date(2026, 1, 1 + i % 28),
            held_out=held_out,
        )
        for i in range(n)
    ]


def plant_one(case: str, seed: int = 0):
    """One invoice planted as `case` among a few clean ones, checked against the policy like the generator does."""

    bills = invoices(4, held_out=True)
    planter = Planter(invoices=bills, lookalikes={"V0000": "V0099"}, seed=seed)
    for bill in bills[1:]:
        planter.owner[bill.po_number] = bill.doc_id
        planter.plant_case(bill, "match")
    planter.plant_case(bills[0], case)
    check_against_policy(invoices=bills, planted=planter.planted)
    pos = {p.po_number: p for p in planter.planted.purchase_orders}
    return bills[0], planter.planted, pos


def test_tolerance_is_the_stricter_limit_rounded_down() -> None:

    assert tolerance(Decimal("123.45")) == Decimal("1.23")
    assert tolerance(Decimal("9999.00")) == Decimal("5.00")


SEEDS = range(10)


@pytest.mark.parametrize("case", ["tolerance_edge", "over_tolerance_edge"])
def test_tolerance_edge_is_at_the_limit_or_one_cent_over(case: str) -> None:

    for seed in SEEDS:
        bill, _, pos = plant_one(case, seed)
        over = abs(pos[bill.po_number].amount - bill.total) - tolerance(bill.total)
        assert over == (0 if case == "tolerance_edge" else Decimal("0.01"))


@pytest.mark.parametrize(
    ("case", "printed_digits", "distance"),
    [
        ("po_typo_digit", 6, 1),
        ("po_typo_transposed", 6, 2),
        ("po_typo_two_digits", 6, 2),
        ("po_typo_dropped", 5, 1),
        ("po_typo_extra", 7, 1),
        ("po_typo_ocr", None, None),
    ],
)
def test_typo_kinds_match_the_one_po_within_two_edits(
    case: str, printed_digits: int | None, distance: int | None
) -> None:

    for seed in SEEDS:
        bill, planted, pos = plant_one(case, seed)
        expected = planted.expected[bill.doc_id]
        assert expected.decision == "auto_approve" and expected.po_number in pos
        real = expected.po_number.removeprefix("PO-")
        printed = printed_po(planted.reprints.get(bill.doc_id, bill.po_text)).removeprefix("PO-")
        assert printed != real
        if printed_digits:
            assert printed.isdigit() and len(printed) == printed_digits
            assert Levenshtein.distance(printed, real) == distance
            assert is_transposition(printed, real) == (case == "po_typo_transposed")
        else:
            assert not printed.isdigit() and printed[0].isdigit()


def test_near_number_decoy_loses_to_the_exact_po() -> None:

    for seed in SEEDS:
        bill, planted, pos = plant_one("near_po_decoy", seed)
        assert planted.expected[bill.doc_id].po_number == bill.po_number
        decoys = [p for p in pos.values() if Levenshtein.distance(p.po_number, bill.po_number) == 1]
        assert len(decoys) == 1 and within_tolerance(bill.total, decoys[0].amount)


def test_near_number_decoy_without_real_po_is_reviewed() -> None:

    for seed in SEEDS:
        bill, planted, pos = plant_one("near_po_no_real", seed)
        assert bill.po_number not in pos
        assert planted.expected[bill.doc_id].reason == "no_open_po"
        (decoy,) = [p for p in pos.values() if Levenshtein.distance(p.po_number, bill.po_number) == 1]
        assert not within_tolerance(bill.total, decoy.amount)


def test_lookalike_vendors_po_is_refused() -> None:
    bill, planted, pos = plant_one("lookalike_vendor_po")
    assert pos[bill.po_number].vendor_id == "V0099"
    assert planted.expected[bill.doc_id].reason == "po_belongs_to_other_vendor_or_invoice"


def test_two_fitting_pos_within_two_edits_go_to_review() -> None:

    bill = Bill("d", "V1", "INV1", "PO-551203", "GBP", Decimal("100.00"))
    pos = [PO(n, "V1", Decimal("100.00"), "GBP", "open") for n in ("PO-551208", "PO-551233")]
    assert decide([bill], pos)["d"].reason == "no_open_po"
    assert decide([bill], pos[:1])["d"].po_number == "PO-551208"


def test_held_out_cases_are_drawn_only_for_held_out_vendors() -> None:

    planter = Planter(invoices=invoices(1), lookalikes={}, seed=0)
    drawn = {planter.draw_case(held_out=False) for _ in range(2000)}
    assert not any(CASES[c].held_out for c in drawn)
    assert any(CASES[c].held_out for c in {planter.draw_case(held_out=True) for _ in range(2000)})


# Scan boxes


def test_degraded_box_still_covers_the_text(tmp_path: Path) -> None:
    pytest.importorskip("formfill")
    import cv2
    import numpy as np
    import pymupdf
    from formfill.augment import transform_rect

    from synthetic.scans import Degradation

    pdf = tmp_path / "one_word.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((400, 700), "PO-551203", fontsize=14)  # far from the centre, where rotation moves it most
        doc.save(pdf)
    with pymupdf.open(pdf) as doc:
        (word,) = doc[0].get_text("words")
        degradation = Degradation(
            severity="awful",
            raster_dpi=120,
            dpi=200,
            rotation_deg=-5.5,
            corner_shifts=[(0.02, -0.01), (-0.025, 0.02), (0.01, 0.03), (-0.02, -0.015)],
        )
        image, matrix = degradation.apply(doc[0], seed=0)
    height, width = image.shape[:2]
    _, (x0, y0, x1, y1) = transform_rect(matrix, tuple(word[:4]), (width, height))
    ys, xs = np.nonzero(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 128)
    slack = 3  # px: anti-aliasing and the low-resolution raster
    assert xs.min() >= x0 - slack and xs.max() <= x1 + slack and ys.min() >= y0 - slack and ys.max() <= y1 + slack
    # Tight too: the ink spans most of the box, so the box is not just the whole page.
    assert (xs.max() - xs.min()) > 0.8 * (x1 - x0)
