from pathlib import Path

import pytest
from langgraph.store.memory import InMemoryStore

from invoice_agent.agent import InvoiceWorkflow, memory_checkpointer, new_invoice
from invoice_agent.memory.vendor_memory import PROMOTE_AFTER, VendorMemory
from invoice_agent.reading.document import Document, load_document
from invoice_agent.reading.llm import RawFields
from tests.test_graph import Agent, db_path  # noqa: F401  (fixture)
from tests.test_reader import ALL_CITED, GOOD, Fake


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
def hinted(db_path: Path) -> tuple[Agent, Hinted, VendorMemory]:  # noqa: F811
    store, reader = InMemoryStore(), Hinted()
    agent = Agent(db_path, field_reader=reader)
    agent.graph = InvoiceWorkflow.create(db_path, reader).compile(memory_checkpointer(), store=store)
    return agent, reader, VendorMemory(store)


def test_promoted_hints_reach_the_read_call(hinted, digital_pdf: Path) -> None:
    agent, reader, memory = hinted
    for doc_id in ("a", "b", "c"):
        memory.observe(
            "V1",
            load_document(digital_pdf),
            doc_id,
            "po_number",
            None,
            "PO 551203",
            "ann",
        )
    out = agent.invoke("d1", new_invoice("d1", digital_pdf))
    assert reader.hints == ['- po_number: the value printed next to "PO Number" (3 reviewer corrections)']
    assert out.value.hint_vendor_id == "V1" and set(out.value.hints) == {"po_number"}
    assert out.value.decision == "approved"
    assert memory.served_hints("V1")[0].confirmations == ["d1"]


def test_without_a_store_no_hints(db_path: Path, digital_pdf: Path) -> None:  # noqa: F811
    reader = Hinted()
    Agent(db_path, field_reader=reader).invoke("d1", new_invoice("d1", digital_pdf))
    assert reader.hints == [None]


def test_observation_recorded_once_per_resume(hinted, digital_pdf: Path) -> None:
    agent, _, memory = hinted
    assert agent.invoke("d1", new_invoice("d1", digital_pdf)).interrupts[0].value["reason"] == "no_po_on_invoice"
    agent.resume("d1", action="correct", reviewer="ann")  # invalid: `review` runs again and re-interrupts
    out = agent.resume("d1", action="pick_po", reviewer="ann", value="PO-551203")
    assert out.value.decision == "approved"
    [hint] = memory.hints("V1")
    assert hint.anchor == "PO Number" and [o.doc_id for o in hint.observations] == ["d1"]
    assert agent.query("SELECT count(*) FROM corrections") == [(1,)]


def test_no_leakage_a_read_sees_only_earlier_corrections(hinted, digital_pdf: Path) -> None:
    agent, reader, memory = hinted
    for n in range(PROMOTE_AFTER + 1):
        doc_id = f"d{n}"
        out = agent.invoke(doc_id, new_invoice(doc_id, digital_pdf))
        if out.interrupts and out.interrupts[0].value["invoice"]["po_number"] is None:
            out = agent.resume(doc_id, action="pick_po", reviewer="ann", value="PO-551203")
        while out.interrupts:  # duplicate invoice number or taken PO
            out = agent.resume(doc_id, action="reject", reviewer="ann")
    assert reader.hints[:PROMOTE_AFTER] == [None] * PROMOTE_AFTER
    assert reader.hints[-1] is not None
    [hint] = memory.hints("V1")
    assert [o.doc_id for o in hint.observations] == [f"d{n}" for n in range(PROMOTE_AFTER)]
