"""The two model calls per invoice: read the fields from the page images, then cite the words they
were printed in. Parsing, validation and confidence happen in code.

Separate calls because one call doing both jobs does each worse, and the split lets code check the
read value against the cited words.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import anthropic
from langsmith import get_current_run_tree, traceable
from pydantic import BaseModel, Field

from invoice_agent.domain.invoice import FieldName
from invoice_agent.reading.document import Document
from invoice_agent.reading.prompts import PromptSet, load_prompts

DEFAULT_MODEL = "claude-haiku-5-5"

type _CallName = Literal["read", "locate", "plain"]

_PLAIN_SYSTEM = """\
Read this vendor invoice and return its fields as printed. Use null for a field it does not print.
"""


class RawFields(BaseModel):
    """Read answer: each field copied exactly as printed, or null when the invoice does not show it."""

    po_number: str | None = Field(description="The buyer's purchase order number")
    invoice_number: str | None = Field(description="The vendor's invoice number")
    vendor_name: str | None = Field(description="The company that issued the invoice")
    currency: str | None = Field(description="Currency code or symbol of the total")
    total_amount: str | None = Field(description="The final amount due, including tax")


class Citation(BaseModel):
    """The words one field was printed in."""

    field: FieldName
    word_ids: list[int] = Field(description="Numbers of the value's words only, never its label; [] if not in the text")


class Citations(BaseModel):
    """Locate answer."""

    citations: list[Citation]


class NumberedWords(BaseModel):
    """Every word of the document shown as `[n]text`, and where each number points."""

    text: str
    # Number shown to the model -> (page number, index in page.words).
    words: dict[int, tuple[int, int]]


def number_words(document: Document) -> NumberedWords:
    """Numbers start at 1 and run across pages; one printed line per text line."""
    words: dict[int, tuple[int, int]] = {}
    blocks = []
    for page in document.pages:
        lines: dict[tuple[int, int], list[str]] = {}
        for index, word in enumerate(page.words):
            number = len(words) + 1
            words[number] = (page.number, index)
            lines.setdefault(word.line, []).append(f"[{number}]{word.text}")
        body = "\n".join(" ".join(line) for line in lines.values())
        blocks.append(f"=== Page {page.number} ({page.source}) ===\n{body}")
    return NumberedWords(text="\n\n".join(blocks), words=words)


def read_prompt(document: Document, hints: str | None = None, prompts: PromptSet | None = None) -> str:
    """Text sent after the page images in the read call; `hints` are notes kept about this vendor."""
    prompts = prompts or load_prompts()
    notes = prompts.read_notes.format(hints=hints) if hints else ""
    return prompts.read.format(notes=notes, text=document.text)


def locate_prompt(fields: RawFields, numbered: NumberedWords, prompts: PromptSet | None = None) -> str:
    """Text sent after the page images in the locate call: the numbered words and the values to cite."""
    prompts = prompts or load_prompts()
    values = "\n".join(f"- {name}: {value}" for name, value in fields.model_dump().items() if value is not None)
    return prompts.locate.format(numbered=numbered.text, values=values)


class FieldReader(Protocol):
    """The two model calls; tests swap in a fake."""

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        """The five fields as printed."""

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        """Which numbered words each read value came from."""


class RefusedError(RuntimeError):
    """The model declined to answer."""


class ModelCall(BaseModel):
    """Usage of one API call, for the cost and latency report."""

    name: _CallName
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float


class ClaudeFieldReader:
    """`FieldReader` on the Claude API, with structured outputs for both calls.

    `calls` collects every call's usage until `take_calls`; `prompt_version` None means the released one.
    """

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = DEFAULT_MODEL,
        prompt_version: str | None = None,
    ) -> None:
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.prompts = load_prompts(prompt_version)
        self.calls: list[ModelCall] = []

    def read(self, document: Document, hints: str | None = None) -> RawFields:
        """The five fields as printed."""
        prompt = read_prompt(document, hints, self.prompts)
        return self._ask(
            source=document.path,
            name="read",
            system=self.prompts.read_system,
            content=[*_page_images(document), {"type": "text", "text": prompt}],
            schema=RawFields,
        )

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        """Which numbered words each read value came from."""
        prompt = locate_prompt(fields, numbered, self.prompts)
        return self._ask(
            source=document.path,
            name="locate",
            system=self.prompts.locate_system,
            content=[*_page_images(document), {"type": "text", "text": prompt}],
            schema=Citations,
        )

    def read_plain(self, path: Path) -> RawFields:
        """Baseline for the cost report: the PDF straight to the model, no OCR, word numbers or validation."""
        data = base64.standard_b64encode(path.read_bytes()).decode()
        content = [
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": data,
                },
            },
            {"type": "text", "text": "Read the invoice fields."},
        ]
        return self._ask(
            source=path,
            name="plain",
            system=_PLAIN_SYSTEM,
            content=content,
            schema=RawFields,
        )

    def take_calls(self) -> list[ModelCall]:
        """Calls since the last take, e.g. one invoice's."""
        calls, self.calls = self.calls, []
        return calls

    # `name="ask"` keeps the LangSmith run name from before the method went private.
    @traceable(
        name="ask",
        run_type="llm",
        process_inputs=lambda i: _trace_inputs(i),
        metadata={"ls_provider": "anthropic"},
    )
    def _ask[T: BaseModel](
        self,
        source: Path,
        name: _CallName,
        system: str,
        content: list[dict[str, Any]],
        schema: type[T],
    ) -> T:
        """One call, answered in `schema`.

        Raises:
            RefusedError: The model declined.
            ValueError: No answer in the schema, e.g. cut off at max_tokens.
        """
        start = time.perf_counter()
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
        )
        usage = response.usage
        # Recorded before the checks below: a refused or cut-off call is still billed.
        self.calls.append(
            ModelCall(
                name=name,
                model=self.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                seconds=time.perf_counter() - start,
            )
        )
        if run := get_current_run_tree():
            version = "plain" if name == "plain" else self.prompts.version
            run.set(
                metadata={"ls_model_name": self.model, "prompt_version": version},
                usage_metadata={
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.input_tokens + usage.output_tokens,
                },
            )
        if response.stop_reason == "refusal":
            raise RefusedError(f"{source.name}: {response.stop_details}")
        if response.parsed_output is None:
            raise ValueError(f"{source.name}: no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output


def _page_images(document: Document) -> list[dict[str, Any]]:
    """Content blocks with each page's PNG, labelled by page number."""
    blocks: list[dict[str, Any]] = []
    for page in document.pages:
        data = base64.standard_b64encode(page.image).decode()
        blocks.append({"type": "text", "text": f"Image of page {page.number}:"})
        blocks.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": data},
            }
        )
    return blocks


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """The prompt without page images or PDF: base64 would bloat every trace."""
    content = [b for b in inputs["content"] if b["type"] == "text"]
    return {
        "document": str(inputs["source"]),
        "messages": [
            {"role": "system", "content": inputs["system"]},
            {"role": "user", "content": content},
        ],
    }
