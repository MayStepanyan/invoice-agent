from langgraph.store.memory import InMemoryStore

from invoice_agent.memory import PROMOTE_AFTER, VendorMemory
from invoice_agent.memory.vendor_memory import _label_near
from invoice_agent.reading.document import Document
from tests.conftest import one_page, word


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


def teach(
    memory: VendorMemory,
    *doc_ids: str,
    corrected: str = "PO-551203",
    vendor: str = "V1",
) -> None:
    for doc_id in doc_ids:
        memory.observe(
            vendor_id=vendor,
            document=INVOICE,
            doc_id=doc_id,
            field="po_number",
            wrong="OC-123456",
            corrected=corrected,
            reviewer="ann",
        )


def test_label_left_of_the_value() -> None:
    assert _label_near(INVOICE, "PO-551203", "po_number") == "PO Number"
    assert _label_near(INVOICE, "OC-123456", "po_number") == "Our order no."


def test_hint_is_served_only_after_the_threshold() -> None:
    memory = VendorMemory(InMemoryStore())
    teach(memory, *[f"d{i}" for i in range(PROMOTE_AFTER - 1)])
    assert memory.served_hints("V1") == []
    teach(memory, "dlast")
    [hint] = memory.served_hints("V1")
    assert (hint.anchor, hint.avoid, hint.status, hint.confidence) == (
        "PO Number",
        "Our order no.",
        "promoted",
        1.0,
    )
    assert {o.doc_id for o in hint.observations} == {"d0", "d1", "dlast"}
    assert all(o.reviewer == "ann" and o.at for o in hint.observations)
    assert memory.served_hints("V2") == []  # profiles are per vendor
    assert VendorMemory.prompt_notes([hint]) == (
        '- po_number: the value printed next to "PO Number",'
        ' not the one next to "Our order no." (3 reviewer corrections)'
    )
    assert VendorMemory.prompt_notes([]) is None


def test_correcting_one_doc_twice_counts_once() -> None:
    memory = VendorMemory(InMemoryStore())
    teach(memory, "d1", "d1", "d2")
    assert memory.served_hints("V1") == []
    assert len(memory.hints("V1")[0].observations) == 2


def test_conflicting_corrections_demote_a_hint() -> None:
    memory = VendorMemory(InMemoryStore())
    teach(memory, "d1", "d2", "d3")
    teach(memory, "d4", "d5", corrected="OC-123456")  # reviewers now point at the other label
    by_anchor = {h.anchor: h for h in memory.hints("V1")}
    assert by_anchor["PO Number"].status == "demoted"
    assert by_anchor["PO Number"].confidence == 0.6
    assert memory.served_hints("V1") == []


def test_confirm_counts_only_promoted_hints_once() -> None:
    memory = VendorMemory(InMemoryStore())
    teach(memory, "d1", "d2")
    memory.confirm("V1", ["po_number"], "d9")
    assert memory.hints("V1")[0].confirmations == []
    teach(memory, "d3")
    memory.confirm("V1", ["po_number"], "d9")
    memory.confirm("V1", ["po_number"], "d9")
    assert memory.served_hints("V1")[0].confirmations == ["d9"]


def test_value_not_on_the_page_is_not_observed() -> None:
    memory = VendorMemory(InMemoryStore())
    hint = memory.observe("V1", INVOICE, "d1", "po_number", None, "PO-999999", "ann")
    assert hint is None and memory.hints("V1") == []


def test_disable_and_remove() -> None:
    memory = VendorMemory(InMemoryStore())
    teach(memory, "d1", "d2", "d3")
    memory.disable("V1", "po_number", "PO Number", reason="wrong after layout change")
    assert memory.served_hints("V1") == []
    assert memory.hints("V1")[0].status == "disabled"
    memory.remove("V1", "po_number", "PO Number")
    assert memory.hints("V1") == []
