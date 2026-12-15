import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from invoice_agent.graph import Context, build, start
from tests.test_pipeline import ALL_CITED, GOOD, Fake

CITED = {"page": 1, "bbox": [0, 0, 10, 10], "word_confidence": 1.0, "method": "cited", "matches": True}


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "purchasing.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(
            """
            CREATE TABLE config (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE vendors (vendor_id TEXT PRIMARY KEY, name TEXT, tax_id TEXT, address TEXT, currency TEXT);
            CREATE TABLE purchase_orders (
                po_number TEXT PRIMARY KEY, vendor_id TEXT, amount_cents INTEGER, currency TEXT, status TEXT,
                issued_on TEXT
            );
            INSERT INTO config VALUES ('tolerance_pct', '0.01'), ('tolerance_abs', '5.00');
            INSERT INTO vendors VALUES ('V1', 'Acme Industrial Supply Ltd', 'x', 'x', 'GBP'),
                                       ('V2', 'Other Co', 'x', 'x', 'GBP'),
                                       ('V3', 'Acme Industrial Supply Group Ltd', 'x', 'x', 'GBP'),
                                       ('V4', 'Twin Ltd', 'x', 'x', 'GBP');
            INSERT INTO purchase_orders VALUES
                ('PO-551203', 'V1', 144000, 'GBP', 'open', '2026-01-01'),
                ('PO-000002', 'V1', 50000, 'GBP', 'paid', '2026-01-01'),
                ('PO-000003', 'V2', 144000, 'GBP', 'open', '2026-01-01'),
                ('PO-000004', 'V1', 144000, 'USD', 'open', '2026-01-01'),
                ('PO-000005', 'V1', 143500, 'GBP', 'open', '2026-01-01'),
                ('PO-000006', 'V1', 143499, 'GBP', 'open', '2026-01-01'),
                ('PO-700001', 'V4', 144000, 'GBP', 'open', '2026-01-01'),
                ('PO-700003', 'V4', 144100, 'GBP', 'open', '2026-01-01');
            """
        )
    return path


class Agent:
    """The graph with one checkpointer, run one doc at a time like the eval does."""

    def __init__(self, db_path: Path, extractor: Any = None) -> None:
        self.graph = build(checkpointer=InMemorySaver())
        self.context = Context(db_path=str(db_path), extractor=extractor)
        self.db_path = db_path

    def run(self, doc_id: str, **fields: str | None) -> Any:
        """Start with read fields that are all cited exactly, so confidence is 1.0."""
        raw = {**GOOD.model_dump(), "currency": "GBP", "total_amount": "1440.00", **fields}
        state = {**start(doc_id, "unused.pdf"), "raw": raw, "locations": {k: CITED for k in raw if raw[k]}}
        return self.invoke(doc_id, state)

    def invoke(self, doc_id: str, payload: Any) -> Any:
        return self.graph.invoke(
            payload, {"configurable": {"thread_id": doc_id}}, context=self.context, version="v2"
        )

    def resume(self, doc_id: str, **answer: str) -> Any:
        return self.invoke(doc_id, Command(resume=answer))

    def query(self, sql: str) -> list[tuple]:
        with sqlite3.connect(self.db_path) as db:
            return db.execute(sql).fetchall()


def reason(output: Any) -> str | None:
    return output.interrupts[0].value["reason"] if output.interrupts else None


@pytest.fixture
def agent(db_path: Path) -> Agent:
    return Agent(db_path)


def test_clean_match_is_approved_and_claims_the_po(agent: Agent) -> None:
    out = agent.run("d1")
    assert not out.interrupts
    assert out.value["decision"] == "approved" and out.value["decided_by"] == "agent"
    assert agent.query("SELECT * FROM po_claims") == [("PO-551203", "d1")]
    assert agent.query("SELECT decision, po_number FROM decisions") == [("approved", "PO-551203")]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"po_number": "PO-000005"}, None),  # 5.00 off: the absolute limit, inclusive
        ({"po_number": "PO-000006"}, "amount_out_of_tolerance"),  # 5.01 off
        ({"po_number": "PO-000004"}, "currency_mismatch"),
        ({"po_number": "PO-000002"}, "po_not_open"),
        ({"po_number": "PO-999999"}, "no_open_po"),
        ({"po_number": None}, "no_po_on_invoice"),
        ({"po_number": "PO-000003"}, "po_belongs_to_other_vendor_or_invoice"),
        ({"vendor_name": "Nobody Ltd"}, "unknown_vendor"),
        ({"vendor_name": "Acme Industrial Supply Gp Ltd"}, "unknown_vendor"),  # as close to V1 as to V3
        ({"total_amount": "-3"}, "extraction_failed"),
    ],
)
def test_checks(agent: Agent, fields: dict[str, str | None], expected: str | None) -> None:
    assert reason(agent.run("d1", **fields)) == expected


def test_low_confidence_field_goes_to_review(agent: Agent) -> None:
    raw = {**GOOD.model_dump(), "currency": "GBP", "total_amount": "1440.00"}
    locations = {k: CITED for k in raw} | {"total_amount": {**CITED, "word_confidence": 0.3}}
    out = agent.invoke("d1", {**start("d1", "x.pdf"), "raw": raw, "locations": locations})
    assert reason(out) == "low_confidence"
    assert out.interrupts[0].value["detail"] == "total_amount"


def test_duplicate_invoice_number(agent: Agent) -> None:
    agent.run("d1")
    out = agent.run("d2")
    assert reason(out) == "duplicate_invoice"
    assert "d1" in out.interrupts[0].value["detail"]


def test_second_invoice_on_a_claimed_po(agent: Agent) -> None:
    agent.run("d1")
    assert reason(agent.run("d2", invoice_number="INV-2")) == "po_belongs_to_other_vendor_or_invoice"


def test_po_stays_claimed_during_review_and_is_freed_on_reject(agent: Agent) -> None:
    assert reason(agent.run("d1", total_amount="1500.00")) == "amount_out_of_tolerance"
    assert reason(agent.run("d2", invoice_number="INV-2")) == "po_belongs_to_other_vendor_or_invoice"

    out = agent.resume("d1", action="reject", reviewer="ann")
    assert out.value["decision"] == "rejected"
    assert agent.query("SELECT * FROM po_claims") == []
    assert not agent.run("d3", invoice_number="INV-3").interrupts


def test_reviewer_approves_over_a_failed_check(agent: Agent) -> None:
    agent.run("d1", po_number="PO-000004")
    out = agent.resume("d1", action="approve", reviewer="ann")
    assert out.value["decision"] == "approved"
    assert agent.query("SELECT po_number, reason, decided_by FROM decisions") == [
        ("PO-000004", "currency_mismatch", "ann")
    ]


def test_correction_reruns_the_checks_and_is_logged_once(agent: Agent) -> None:
    agent.run("d1", vendor_name="Northwind Traders")
    out = agent.resume("d1", action="correct", reviewer="ann", field="vendor_name", value="Acme Industrial Supply Ltd")
    assert out.value["decision"] == "approved" and out.value["decided_by"] == "agent"
    assert out.value["verified"] == ["vendor_name"]
    assert agent.query("SELECT field, old_value, new_value, reviewer FROM corrections") == [
        ("vendor_name", "Northwind Traders", "Acme Industrial Supply Ltd", "ann")
    ]


def test_pick_po_when_none_was_printed(agent: Agent) -> None:
    agent.run("d1", po_number=None)
    out = agent.resume("d1", action="pick_po", reviewer="ann", value="PO-551203")
    assert out.value["decision"] == "approved"
    assert out.value["invoice"]["po_number"]["confidence"] == 1.0
    assert agent.query("SELECT * FROM po_claims") == [("PO-551203", "d1")]


def test_correction_to_another_po_moves_the_claim(agent: Agent) -> None:
    agent.run("d1", total_amount="1500.00")
    assert reason(agent.resume("d1", action="pick_po", reviewer="ann", value="PO-000006")) == "amount_out_of_tolerance"
    assert agent.query("SELECT * FROM po_claims") == [("PO-000006", "d1")]


def test_invalid_answer_asks_again(agent: Agent) -> None:
    agent.run("d1", po_number=None)
    out = agent.resume("d1", action="correct", reviewer="ann")
    assert reason(out) == "no_po_on_invoice"
    assert out.interrupts[0].value["detail"].startswith("invalid review answer")


def test_from_pdf_with_extractor(db_path: Path, digital_pdf: Path) -> None:
    agent = Agent(db_path, extractor=Fake(GOOD, ALL_CITED))
    out = agent.invoke("d1", start("d1", digital_pdf))
    assert not out.interrupts
    assert out.value["po_number"] == "PO-551203"
    assert out.value["invoice"]["currency"]["value"] == "GBP"


def test_fuzzy_vendor_name(agent: Agent) -> None:
    out = agent.run("d1", vendor_name="ACME Industrial Suply Ltd.")
    assert out.value["decision"] == "approved"
    assert out.value["vendor_match"]["method"] == "fuzzy" and out.value["vendor_id"] == "V1"


def test_ambiguous_vendor_lists_candidates(agent: Agent) -> None:
    out = agent.run("d1", vendor_name="Acme Industrial Supply Gp Ltd")
    assert {c["vendor_id"] for c in out.interrupts[0].value["candidates"]} >= {"V1", "V3"}


def test_po_one_digit_off_matches_when_amount_agrees(agent: Agent) -> None:
    out = agent.run("d1", po_number="PO-551208")
    assert out.value["decision"] == "approved"
    assert (out.value["po_number"], out.value["po_match"]) == ("PO-551203", "fuzzy")


def test_po_one_digit_off_with_wrong_amount_is_not_matched(agent: Agent) -> None:
    out = agent.run("d1", po_number="PO-551208", total_amount="900.00")
    assert reason(out) == "no_open_po"


def test_two_fuzzy_hits_go_to_review(agent: Agent) -> None:
    # PO-700002 is one digit from both of Twin Ltd's POs, and 1440.50 is within tolerance of each.
    out = agent.run("d1", vendor_name="Twin Ltd", po_number="PO-700002", total_amount="1440.50")
    assert reason(out) == "no_open_po"
    assert [c["po_number"] for c in out.interrupts[0].value["candidates"]] == ["PO-700001", "PO-700003"]


def test_no_po_printed_offers_candidates(agent: Agent) -> None:
    out = agent.run("d1", po_number=None)
    found = out.interrupts[0].value["candidates"]
    assert found[0] == {"po_number": "PO-551203", "amount": "1440.00", "currency": "GBP", "within_tolerance": True}
    assert "PO-000004" not in {c["po_number"] for c in found}  # USD


def test_scanned_po_is_reread(agent: Agent, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("invoice_agent.document.reread_region", lambda *a, **k: "PO 551203")
    raw = {**GOOD.model_dump(), "currency": "GBP", "total_amount": "1440.00", "po_number": "PO 55l2O3"}
    state = {**start("d1", "x.pdf"), "raw": raw, "locations": {k: CITED for k in raw}, "scanned_pages": [1]}
    out = agent.invoke("d1", state)
    assert (out.value["po_number"], out.value["po_match"]) == ("PO-551203", "reread")
