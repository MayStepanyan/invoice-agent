"""Two model calls per invoice: read the fields from the page images, then cite the words they were
printed in. Parsing, validation and confidence happen in code.

Separate calls because one call doing both jobs does each worse, and the split lets code check the
read value against the cited words.
"""

from __future__ import annotations

import base64
from typing import Any, Literal, Protocol

import anthropic
from pydantic import BaseModel, Field

from invoice_agent.document import Document

MODEL = "claude-haiku-5-5"

FieldName = Literal["po_number", "invoice_number", "vendor_name", "currency", "total_amount"]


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
    words: dict[int, tuple[int, int]]  # number shown to the model -> (page number, index in page.words)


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


class Extractor(Protocol):
    """The two model calls; tests swap in a fake."""

    def read(self, document: Document) -> RawFields: ...

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations: ...


class RefusedError(RuntimeError):
    """The model declined to answer."""


READ_SYSTEM = """\
You read vendor invoices sent to the buyer's accounts payable team. You get the page images and \
their text; the text comes from the PDF or from OCR and may hold OCR errors, so trust the image.

Copy each value exactly as printed: keep its separators, prefixes and symbols, do not reformat, \
correct or translate it. Use null when the invoice does not print the field.

- vendor_name: the company that issued the invoice and is owed the money, usually in the header \
or letterhead. Not the "Bill to" / "Customer" party, which is the buyer.
- invoice_number: the vendor's number for this invoice ("Invoice #", "Invoice No.", "Number").
- po_number: the buyer's purchase order number ("PO", "Purchase Order", "Order No.", "Your \
order", "Your reference", "Customer PO"), wherever it is printed, footer included. Not the \
vendor's own sales order, job, delivery or order-confirmation number.
- total_amount: the final amount due, tax included ("Total", "Amount due", "Balance due"); never \
the subtotal, net amount or tax line. The number only, without the currency.
- currency: the currency code or symbol printed with the total ("USD", "$", "£"). If none is \
printed next to it, the one in the amount column header.
"""

LOCATE_SYSTEM = """\
You locate values that were already read from an invoice. The values are final: do not re-read, \
correct, add or skip any.

The text lists every word with a number: [12]1,440.00 means the word "1,440.00" is word 12. \
Lines follow the printed rows. Use the page images to see which row and block each value belongs \
to, and the text to cite its words. Use only numbers from the text.

For each listed field, give word_ids: the numbers of the value's own words, never its label. \
When the same text is printed more than once, cite the copy the field means: the total on the \
"Total" row, not the subtotal; the currency next to the total, not in a column header. When a \
word holds the value together with other characters, like "$2,488.63" for the currency "$", cite \
that word. If the value's words are not in the text, return [].
"""


def read_prompt(document: Document) -> str:
    """Text sent after the page images in the read call."""
    return f"Text of the pages:\n\n{document.text}\n\nRead the invoice fields."


def locate_prompt(fields: RawFields, numbered: NumberedWords) -> str:
    """Text sent after the page images in the locate call: the numbered words and the values to cite."""
    values = "\n".join(f"- {name}: {value}" for name, value in fields.model_dump().items() if value is not None)
    return f"Text with word numbers:\n\n{numbered.text}\n\nFields to locate:\n{values}\n\nCite the word numbers of every listed field."


def page_images(document: Document) -> list[dict[str, Any]]:
    """Content blocks with each page's PNG, labelled by page number."""
    blocks: list[dict[str, Any]] = []
    for page in document.pages:
        blocks.append({"type": "text", "text": f"Image of page {page.number}:"})
        data = base64.standard_b64encode(page.image).decode()
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
    return blocks


class ClaudeExtractor:
    """`Extractor` on the Claude API, with structured outputs for both calls."""

    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL) -> None:
        self.client = client or anthropic.Anthropic()
        self.model = model

    def read(self, document: Document) -> RawFields:
        content = [*page_images(document), {"type": "text", "text": read_prompt(document)}]
        return self.ask(document=document, system=READ_SYSTEM, content=content, schema=RawFields)

    def locate(self, document: Document, fields: RawFields, numbered: NumberedWords) -> Citations:
        content = [*page_images(document), {"type": "text", "text": locate_prompt(fields=fields, numbered=numbered)}]
        return self.ask(document=document, system=LOCATE_SYSTEM, content=content, schema=Citations)

    def ask[T: BaseModel](self, document: Document, system: str, content: list[dict[str, Any]], schema: type[T]) -> T:
        """One call, answered in `schema`.

        Raises:
            RefusedError: The model declined.
            ValueError: No answer in the schema, e.g. cut off at max_tokens.
        """
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
        )
        if response.stop_reason == "refusal":
            raise RefusedError(f"{document.path.name}: {response.stop_details}")
        if response.parsed_output is None:
            raise ValueError(f"{document.path.name}: no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output
