from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from invoice_agent import memory
from invoice_agent.document import Document
from invoice_agent.extract import RawFields
from invoice_agent.graph import build, load_document, start
from invoice_agent.vendors import Candidate, FuzzIndex, find_in_lines
from tests.conftest import one_page, word
from tests.test_graph import Agent, db_path  # noqa: F401  (fixture)
from tests.test_pipeline import ALL_CITED, GOOD, Fake


def page_with(*lines: tuple[float, str]) -> Document:
    """One page; each (y, text) line starts at x=60, words 10 pt high and 4 pt apart."""
    words = []
    for n, (y, text) in enumerate(lines):
        x = 60
        for token in text.split():
            words.append(word(token, (x, y, x + 6 * len(token), y + 10), line=(n, 0)))
            x += 6 * len(token) + 4
    return one_page(words)


INVOICE = page_with((100, "PO Number: PO-551203"), (120, "Our order no.: OC-123456"))


def teach(store: InMemoryStore, *doc_ids: str, corrected: str = "PO-551203", vendor: str = "V1") -> None:
    for doc_id in doc_ids:
        memory.observe(
            store, vendor_id=vendor, document=INVOICE, doc_id=doc_id, field="po_number", wrong="OC-123456",
            corrected=corrected, reviewer="ann",
        )


def test_label_left_of_the_value() -> None:
    assert memory.label_near(INVOICE, "PO-551203", "po_number") == "PO Number"
    assert memory.label_near(INVOICE, "OC-123456", "po_number") == "Our order no."


def test_hint_is_served_only_after_the_threshold() -> None:
    store = InMemoryStore()
    teach(store, *[f"d{i}" for i in range(memory.PROMOTE_AFTER - 1)])
    assert memory.served(store, "V1") == []
    teach(store, "dlast")
    [hint] = memory.served(store, "V1")
    assert (hint.anchor, hint.avoid, hint.status, hint.confidence) == ("PO Number", "Our order no.", "promoted", 1.0)
    assert {o.doc_id for o in hint.observations} == {"d0", "d1", "dlast"}
    assert all(o.reviewer == "ann" and o.at for o in hint.observations)
    assert memory.served(store, "V2") == []  # profiles are per vendor


def test_correcting_one_doc_twice_counts_once() -> None:
    store = InMemoryStore()
    teach(store, "d1", "d1", "d2")
    assert memory.served(store, "V1") == []
    assert len(memory.profile(store, "V1")[0].observations) == 2


def test_conflicting_corrections_demote_a_hint() -> None:
    store = InMemoryStore()
    teach(store, "d1", "d2", "d3")
    teach(store, "d4", "d5", corrected="OC-123456")  # reviewers now point at the other label
    by_anchor = {h.anchor: h for h in memory.profile(store, "V1")}
    assert by_anchor["PO Number"].status == "demoted" and by_anchor["PO Number"].confidence == 0.6
    assert memory.served(store, "V1") == []


def test_disable_and_remove() -> None:
    store = InMemoryStore()
    teach(store, "d1", "d2", "d3")
    memory.disable(store, "V1", "po_number", "PO Number", reason="wrong after layout change")
    assert memory.served(store, "V1") == []
    assert memory.profile(store, "V1")[0].status == "disabled"
    memory.remove(store, "V1", "po_number", "PO Number")
    assert memory.profile(store, "V1") == []


def test_find_vendor_in_page_lines() -> None:
    index = FuzzIndex([("V1", "Acme Ltd"), ("V2", "Acme Group Ltd"), ("V3", "Zeta Ltd"), ("V4", "Zeta Co")])
    lines = ["INVOICE", "Acme Group Ltd", "12 Mill Lane"]
    assert find_in_lines(index, lines) == Candidate(vendor_id="V2", name="Acme Group Ltd", score=1.0)
    assert find_in_lines(index, ["Acme Ltd", "Invoice 12"]).vendor_id == "V1"  # type: ignore[union-attr]
    assert find_in_lines(index, ["Zeta Ltd", "Zeta Co"]) is None  # two vendors printed: no guess
    assert find_in_lines(index, ["Harbor Lane Manufacturing"]) is None


class Hinted(Fake):
    """Misses the PO unless a hint names its label; keeps every hint it was given."""

    def __init__(self) -> None:
        super().__init__(GOOD, ALL_CITED)
        self.hints: list[str | None] = []

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        self.hints.append(hints)
        found = hints is not None and '"PO Number"' in hints
        return self.fields.model_copy(update={"po_number": self.fields.po_number if found else None})


@pytest.fixture
def hinted(db_path: Path) -> tuple[Agent, Hinted, InMemoryStore]:  # noqa: F811
    store, extractor = InMemoryStore(), Hinted()
    agent = Agent(db_path, extractor=extractor)
    agent.graph = build(checkpointer=InMemorySaver(), store=store)
    return agent, extractor, store


def test_promoted_hints_reach_the_read_call(hinted, digital_pdf: Path) -> None:
    agent, extractor, store = hinted
    for doc_id in ("a", "b", "c"):
        memory.observe(
            store, vendor_id="V1", document=load_document(str(digital_pdf)), doc_id=doc_id, field="po_number", wrong=None,
            corrected="PO 551203", reviewer="ann",
        )
    out = agent.invoke("d1", start("d1", digital_pdf))
    assert extractor.hints == ['- po_number: the value printed next to "PO Number" (3 reviewer corrections)']
    assert out.value["hint_vendor_id"] == "V1" and set(out.value["hints"]) == {"po_number"}
    assert out.value["decision"] == "approved"
    assert memory.served(store, "V1")[0].confirmations == ["d1"]


def test_without_a_store_no_hints(db_path: Path, digital_pdf: Path) -> None:  # noqa: F811
    extractor = Hinted()
    Agent(db_path, extractor=extractor).invoke("d1", start("d1", digital_pdf))
    assert extractor.hints == [None]


def test_observation_recorded_once_per_resume(hinted, digital_pdf: Path) -> None:
    agent, _, store = hinted
    assert agent.invoke("d1", start("d1", digital_pdf)).interrupts[0].value["reason"] == "no_po_on_invoice"
    agent.resume("d1", action="correct", reviewer="ann")  # invalid: `review` runs again and re-interrupts
    out = agent.resume("d1", action="pick_po", reviewer="ann", value="PO-551203")
    assert out.value["decision"] == "approved"
    [hint] = memory.profile(store, "V1")
    assert hint.anchor == "PO Number" and [o.doc_id for o in hint.observations] == ["d1"]
    assert agent.query("SELECT count(*) FROM corrections") == [(1,)]


def test_no_leakage_a_read_sees_only_earlier_corrections(hinted, digital_pdf: Path) -> None:
    agent, extractor, store = hinted
    for n in range(memory.PROMOTE_AFTER + 1):
        doc_id = f"d{n}"
        out = agent.invoke(doc_id, start(doc_id, digital_pdf))
        if out.interrupts and out.interrupts[0].value["fields"]["po_number"] is None:
            out = agent.resume(doc_id, action="pick_po", reviewer="ann", value="PO-551203")
        while out.interrupts:  # duplicate invoice number or taken PO
            out = agent.resume(doc_id, action="reject", reviewer="ann")
    assert extractor.hints[: memory.PROMOTE_AFTER] == [None] * memory.PROMOTE_AFTER
    assert extractor.hints[-1] is not None
    [hint] = memory.profile(store, "V1")
    assert [o.doc_id for o in hint.observations] == [f"d{n}" for n in range(memory.PROMOTE_AFTER)]

