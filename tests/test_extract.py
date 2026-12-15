import base64
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import one_page, word

from invoice_agent.extract import (
    MODEL,
    Citation,
    Citations,
    ClaudeExtractor,
    RawFields,
    RefusedError,
    locate_prompt,
    number_words,
    read_prompt,
)

DOC = one_page(
    [
        word("Invoice", (0, 0, 10, 10), (0, 0)),
        word("INV-1", (12, 0, 40, 10), (0, 0)),
        word("Total:", (0, 20, 10, 30), (1, 0)),
        word("£1,440.00", (12, 20, 40, 30), (1, 0)),
    ]
)
FIELDS = RawFields(po_number=None, invoice_number="INV-1", vendor_name="Acme Ltd", currency="£", total_amount="1,440.00")
CITED = Citations(citations=[Citation(field="invoice_number", word_ids=[2])])


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def fake_client(parsed: Any, stop_reason: str = "end_turn") -> Any:
    response = SimpleNamespace(stop_reason=stop_reason, stop_details=None, parsed_output=parsed)
    return SimpleNamespace(messages=FakeMessages(response))


def test_number_words() -> None:
    numbered = number_words(DOC)
    assert numbered.text == "=== Page 1 (text_layer) ===\n[1]Invoice [2]INV-1\n[3]Total: [4]£1,440.00"
    assert numbered.words == {1: (1, 0), 2: (1, 1), 3: (1, 2), 4: (1, 3)}


def test_read_prompt_contains_the_page_text() -> None:
    assert "Total: £1,440.00" in read_prompt(DOC)


def test_locate_prompt_has_numbered_words_and_read_values() -> None:
    prompt = locate_prompt(FIELDS, number_words(DOC))
    assert "[4]£1,440.00" in prompt
    for value in ("INV-1", "Acme Ltd", "1,440.00"):
        assert value in prompt
    assert "po_number" not in prompt  # nothing read, nothing to cite


def test_read_sends_page_image_then_text() -> None:
    client = fake_client(FIELDS)
    assert ClaudeExtractor(client).read(DOC) == FIELDS
    (call,) = client.messages.calls
    assert call["model"] == MODEL == "claude-haiku-5-5"
    assert call["output_format"] is RawFields
    content = call["messages"][0]["content"]
    image = next(b for b in content if b["type"] == "image")
    assert base64.standard_b64decode(image["source"]["data"]) == DOC.pages[0].image
    assert content[-1]["type"] == "text"


def test_locate_asks_for_citations() -> None:
    client = fake_client(CITED)
    assert ClaudeExtractor(client).locate(DOC, FIELDS, number_words(DOC)) == CITED
    (call,) = client.messages.calls
    assert call["output_format"] is Citations
    assert any(b["type"] == "image" for b in call["messages"][0]["content"])


def test_refusal_raises() -> None:
    with pytest.raises(RefusedError):
        ClaudeExtractor(fake_client(None, stop_reason="refusal")).read(DOC)


def test_missing_output_raises() -> None:
    with pytest.raises(ValueError):
        ClaudeExtractor(fake_client(None, stop_reason="max_tokens")).read(DOC)
