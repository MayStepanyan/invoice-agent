import base64
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import one_page, word

from invoice_agent.reading import prompts
from invoice_agent.reading.llm import (
    DEFAULT_MODEL,
    Citation,
    Citations,
    ClaudeFieldReader,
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
FIELDS = RawFields(
    po_number=None,
    invoice_number="INV-1",
    vendor_name="Acme Ltd",
    currency="£",
    total_amount="1,440.00",
)
CITED = Citations(citations=[Citation(field="invoice_number", word_ids=[2])])


class FakeMessages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


def fake_client(parsed: Any, stop_reason: str = "end_turn") -> Any:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=50)
    response = SimpleNamespace(stop_reason=stop_reason, stop_details=None, parsed_output=parsed, usage=usage)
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
    assert ClaudeFieldReader(client).read(DOC) == FIELDS
    (call,) = client.messages.calls
    assert call["model"] == DEFAULT_MODEL == "claude-haiku-5-5"
    assert call["output_format"] is RawFields
    content = call["messages"][0]["content"]
    image = next(b for b in content if b["type"] == "image")
    assert base64.standard_b64decode(image["source"]["data"]) == DOC.pages[0].image
    assert content[-1]["type"] == "text"


def test_locate_asks_for_citations() -> None:
    client = fake_client(CITED)
    assert ClaudeFieldReader(client).locate(DOC, FIELDS, number_words(DOC)) == CITED
    (call,) = client.messages.calls
    assert call["output_format"] is Citations
    assert any(b["type"] == "image" for b in call["messages"][0]["content"])


def test_refusal_raises() -> None:
    with pytest.raises(RefusedError):
        ClaudeFieldReader(fake_client(None, stop_reason="refusal")).read(DOC)


def test_missing_output_raises() -> None:
    with pytest.raises(ValueError):
        ClaudeFieldReader(fake_client(None, stop_reason="max_tokens")).read(DOC)


def test_calls_are_recorded_and_taken() -> None:
    reader = ClaudeFieldReader(fake_client(FIELDS))
    reader.read(DOC)
    (call,) = reader.take_calls()
    assert call.model_dump(exclude={"seconds"}) == {
        "name": "read",
        "model": DEFAULT_MODEL,
        "input_tokens": 1000,
        "output_tokens": 50,
    }
    assert call.seconds >= 0
    assert reader.take_calls() == []


def test_refused_call_is_recorded() -> None:  # billed all the same
    reader = ClaudeFieldReader(fake_client(None, stop_reason="refusal"))
    with pytest.raises(RefusedError):
        reader.read(DOC)
    assert [c.name for c in reader.calls] == ["read"]


def test_read_plain_sends_the_pdf_only(tmp_path: Path) -> None:
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"%PDF-1.7 fake")
    client = fake_client(FIELDS)
    reader = ClaudeFieldReader(client)
    assert reader.read_plain(pdf) == FIELDS
    (call,) = client.messages.calls
    document, text = call["messages"][0]["content"]
    assert base64.standard_b64decode(document["source"]["data"]) == b"%PDF-1.7 fake"
    assert text["type"] == "text"
    assert [c.name for c in reader.calls] == ["plain"]


def test_default_prompts_are_the_released_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(prompts.PROMPT_VERSION_ENV, raising=False)
    assert prompts.load_prompts().version == prompts.RELEASED
    assert ClaudeFieldReader(fake_client(FIELDS)).prompts.version == prompts.RELEASED


def test_env_and_argument_choose_the_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(prompts.PROMPT_VERSION_ENV, "v1")
    assert prompts.load_prompts().version == "v1"
    assert ClaudeFieldReader(fake_client(FIELDS), prompt_version="v2").prompts.version == "v2"


@pytest.mark.parametrize("version", ["v999", "../v1", "latest"])
def test_unknown_version_raises(version: str) -> None:
    with pytest.raises(prompts.UnknownPromptVersionError):
        prompts.load_prompts(version)


def test_every_version_loads_and_the_release_exists() -> None:
    assert prompts.available_versions()[:2] == ["v1", "v2"]
    assert prompts.RELEASED in prompts.available_versions()
    for version in prompts.available_versions():
        prompts.load_prompts(version)


def test_v1_is_the_text_before_versioning() -> None:
    v1 = prompts.load_prompts("v1")
    digest = {name: hashlib.sha256(getattr(v1, name).encode()).hexdigest() for name in ("read_system", "locate_system")}
    assert digest == {
        "read_system": "8235be1be53bb5eb2c6ca0c8f1d0ef6a18f77af43e0804829e9df097055e98e2",
        "locate_system": "e1faca6857d6e8de2cfcb6c1dbb3aaed1221815a33c0cccc9939f996dfab4537",
    }
    hints = "PO is in the footer."
    assert read_prompt(DOC, prompts=v1) == f"Text of the pages:\n\n{DOC.text}\n\nRead the invoice fields."
    assert read_prompt(DOC, hints, prompts=v1) == (
        f"Notes about this vendor's invoices, from earlier reviews:\n{hints}\n\nText of the pages:\n\n{DOC.text}\n\nRead the invoice fields."
    )
    numbered = number_words(DOC)
    values = "- invoice_number: INV-1\n- vendor_name: Acme Ltd\n- currency: £\n- total_amount: 1,440.00"
    assert locate_prompt(FIELDS, numbered, prompts=v1) == (
        f"Text with word numbers:\n\n{numbered.text}\n\nFields to locate:\n{values}\n\nCite the word numbers of every listed field."
    )


def test_v2_only_changes_the_total_rule() -> None:
    v1, v2 = prompts.load_prompts("v1"), prompts.load_prompts("v2")
    assert v2.model_dump(exclude={"version", "read_system"}) == v1.model_dump(exclude={"version", "read_system"})
    assert "leave out the currency code or symbol" in v2.read_system


def test_braces_in_page_text_are_not_template_fields() -> None:
    doc = one_page([word("{total}", (0, 0, 10, 10), (0, 0))])
    assert "{total}" in read_prompt(doc, hints="{notes}")
