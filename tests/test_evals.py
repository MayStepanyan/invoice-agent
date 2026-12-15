import pytest

from evals.compare import regressions
from evals.costs import call_cost, percentile, summarize
from evals.extraction import FIELDS, iou, matches, report, same_place, score
from invoice_agent.reading.llm import RawFields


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


def row(
    doc_id: str,
    wrong: tuple[str, ...] = (),
    valid: bool | None = True,
    calls: list[dict] | None = None,
) -> dict:
    fields = {f: {"correct": f not in wrong, "located": True, "predicted": "x"} for f in FIELDS}
    return {
        "doc_id": doc_id,
        "kind": "digital",
        "valid": valid,
        "fields": fields,
        "prompt_version": "v1",
        "calls": calls or [],
        "seconds": 1.0,
    }


def test_no_regression_when_equal_or_better() -> None:
    base = [row("a", wrong=("total_amount",)), row("b")]
    assert regressions(base, [row("a"), row("b")]) == []
    assert regressions(base, base) == []


def test_regression_names_the_field_and_invoice() -> None:
    found = regressions([row("a"), row("b")], [row("a"), row("b", wrong=("po_number",))])
    assert found[0] == "po_number correct: 100.0% -> 50.0%"
    assert "b po_number no longer correct" in found[1]


def test_a_fix_elsewhere_does_not_hide_a_regression() -> None:
    base = [row("a", wrong=("currency",)), row("b")]
    assert regressions(base, [row("a"), row("b", wrong=("vendor_name",))])


def test_fewer_valid_invoices_is_a_regression() -> None:
    assert regressions([row("a")], [row("a", valid=False)]) == ["valid invoice: 100.0% -> 0.0%"]


def test_runs_over_different_invoices_are_refused() -> None:
    with pytest.raises(ValueError):
        regressions([row("a")], [row("b")])


def test_call_cost() -> None:
    assert call_cost("claude-haiku-5-5", 100_000, 0) == pytest.approx(0.01)  # up to the limit: base rate
    assert call_cost("claude-haiku-5-5", 10_000, 1_000) == pytest.approx(0.0015)
    assert call_cost("claude-haiku-5-5", 200_000, 1_000) == pytest.approx(0.1025)  # long-prompt rates on the whole call
    with pytest.raises(KeyError):
        call_cost("claude-unknown", 1, 1)


def test_percentile() -> None:
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 0.95) == pytest.approx(4.8)
    assert percentile([7.0], 0.95) == 7.0


def test_summarize() -> None:
    read = {"model": "claude-haiku-5-5", "input_tokens": 10_000, "output_tokens": 1_000}
    rows = [row("a", calls=[read, read]), row("b", wrong=("po_number",), calls=[read])]
    rows[1]["seconds"] = 3.0
    s = summarize(rows)
    assert s["cost"] == pytest.approx(0.0015 * 3 / 2)
    assert s["accuracy"] == pytest.approx(9 / 10)
    assert (s["p50"], s["input_tokens"]) == (2.0, 15_000)


def test_summarize_refuses_runs_without_usage() -> None:
    old = row("a")
    del old["calls"]
    with pytest.raises(ValueError):
        summarize([old])


def test_report_breaks_down_by_severity_and_held_out_only_when_labelled() -> None:
    old = [row("a"), row("b", wrong=("po_number",))]
    assert "clean acc" not in report(old) and "held out" not in report(old)
    new = [
        row("a") | {"severity": "clean", "held_out": False},
        row("b", wrong=("po_number",)) | {"severity": "awful", "held_out": True},
    ]
    text = report(new)
    assert text.index("clean acc") < text.index("awful acc")
    assert "seen acc" in text and "held out acc" in text
    assert "n = clean: 1, awful: 1" in text


def test_score_carries_severity_and_held_out() -> None:
    fields = {f: {"value": None, "text": None, "bbox": None, "page": None} for f in FIELDS}
    record = {"doc_id": "a", "kind": "scanned", "fields": fields}
    raw = RawFields(
        po_number=None,
        invoice_number=None,
        vendor_name=None,
        currency=None,
        total_amount=None,
    )
    assert "severity" not in score(record, raw, {}, None, [])
    labelled = record | {
        "degradation": {"severity": "bad", "ops": ["blur"]},
        "held_out": True,
    }
    got = score(labelled, raw, {}, None, [])
    assert (got["severity"], got["held_out"]) == ("bad", True)
