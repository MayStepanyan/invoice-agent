import pytest

from evals.extraction import iou, matches, same_place


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("field", "predicted", "expected", "ok"),
    [
        ("po_number", "PO 551203", "PO-551203", True),
        ("po_number", None, None, True),
        ("po_number", "PO 551203", None, False),
        ("po_number", None, "PO-551203", False),
        ("total_amount", "£1,440.00", "1440.00", True),
        ("total_amount", "1,440.01", "1440.00", False),
        ("total_amount", "n/a", "1440.00", False),
        ("currency", "$", "USD", True),
        ("vendor_name", "johnston, llc", "Johnston LLC", True),
        ("invoice_number", " INV-1 ", "INV-1", True),
    ],
)
def test_matches(field: str, predicted: str | None, expected: str | None, ok: bool) -> None:
    assert matches(field, predicted, expected) is ok


def test_same_place() -> None:
    assert same_place((535, 459, 540, 466), (535, 457, 541, 469))  # tight OCR box on a small label
    assert not same_place((501, 457, 541, 469), (535, 457, 541, 469))  # "2239.56 €" for "€"
