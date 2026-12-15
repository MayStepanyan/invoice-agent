"""Where each read value is printed, and how sure we are of it.

The locate call cites word numbers for each value; `from_citation` turns those into a box. When it
cites nothing usable, `locate` searches the page text instead. `field_confidence` scores the result.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel

from invoice_agent.document import Box, Document, Page, Source, Word
from invoice_agent.extract import NumberedWords
from invoice_agent.money import (
    currency_of,
    is_currency_marker,
    parse_amount,
    parse_currency,
)

MAX_EXTRA_WORDS = 3  # a match may span this many more words than the value, e.g. "PO # 123" for "PO123"
SEARCH_DISCOUNT = (
    0.9  # search can pick the wrong copy of a value; the locate call picked by row
)
OCR_EDITS_PER_CHAR = (
    1 / 6
)  # OCR misreads allowed in the fuzzy pass: 1 in a 6-10 character value

# Labels that say which copy of a value is meant, e.g. the total rather than an equal subtotal.
LABELS: dict[str, tuple[str, ...]] = {
    "po_number": (
        "po",
        "purchase order",
        "order no",
        "your order",
        "your reference",
        "reference",
        "ref",
    ),
    "invoice_number": ("invoice", "number", "no"),
    "vendor_name": (),
    "currency": ("total", "amount due", "balance due"),
    "total_amount": ("total", "amount due", "total due", "balance due"),
}

Matcher = Callable[[str], bool]  # does this printed text say the value?


class Method(StrEnum):
    CITED = "cited"  # the locate call named the words
    SEARCHED = "searched"  # it named none; code found the text


class Location(BaseModel):
    page: int
    bbox: Box
    word_confidence: (
        float  # lowest OCR confidence among the words; 1.0 for a text layer
    )
    method: Method
    matches: bool  # the words say the read value

    @classmethod
    def of_words(
        cls, page: Page, words: Sequence[Word], text: str, method: Method, matches: bool
    ) -> Location:
        return cls(
            page=page.number,
            bbox=value_box(words=words, text=text),
            word_confidence=min(w.confidence for w in words),
            method=method,
            matches=matches,
        )


# Citations


def from_citation(
    word_ids: Sequence[int], numbered: NumberedWords, document: Document, text: str
) -> Location | None:
    """Box of the words the locate call cited for `text`.

    None when the citation is unusable: empty, naming a word that does not exist, or spread over
    several pages. The caller then falls back to `locate`.
    """
    if not word_ids or any(n not in numbered.words for n in word_ids):
        return None
    pages = {numbered.words[n][0] for n in word_ids}
    if len(pages) > 1:
        return None
    page = document.pages[pages.pop() - 1]
    words = [page.words[numbered.words[n][1]] for n in word_ids]
    return Location.of_words(
        page=page,
        words=words,
        text=text,
        method=Method.CITED,
        matches=same_text(printed=joined(words), read=text),
    )


# Comparing printed text with a read value


def same_text(printed: str, read: str) -> bool:
    """Whether the printed words say the read value.

    Amounts compare as numbers ("4,622.08" == "4622.08" != "4,622.03"), a currency compares by code
    ("$" is found in OCR's "$2,488.63"), and anything else ignores case and punctuation
    ("PO 123456" == "PO-123456").
    """
    if is_currency_marker(read):
        return currency_of(printed) == parse_currency(read)
    read_amount, printed_amount = amount_or_none(read), amount_or_none(printed)
    if read_amount is not None and printed_amount is not None:
        return read_amount == printed_amount
    return alnum_key(read) != "" and alnum_key(printed) == alnum_key(read)


def alnum_key(text: str) -> str:
    """Letters and digits only, lowercased."""
    return re.sub(r"[\W_]", "", text.casefold())


def amount_or_none(text: str) -> object | None:
    try:
        return parse_amount(text)
    except ValueError:
        return None


def close_to(text: str) -> Matcher:
    """Matcher for printed text within a few OCR misreads of `text`: "INVO29526?" for "INV0295264"."""
    target = alnum_key(text)
    allowed = max(1, int(len(target) * OCR_EDITS_PER_CHAR))
    return lambda printed: edit_distance(alnum_key(printed), target) <= allowed


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: insertions, deletions and substitutions to turn `a` into `b`."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


# Search fallback


@dataclass
class Hit:
    """A run of words on one printed line that matches the value."""

    page: Page
    lines: list[list[Word]]  # every line of the page, for finding labels
    line: int
    start: int  # index of the first word in its line
    words: list[Word]

    def label_rank(self, labels: Sequence[str]) -> int:
        """0: a label before the value on its line ("Total: 1,440.00"); 1: a label just above it,
        as in a header over a column; 2: no label."""
        if has_label(words=self.lines[self.line][: self.start], labels=labels):
            return 0
        if any(has_label(words=line, labels=labels) for line in self.lines_above()):
            return 1
        return 2

    def lines_above(self) -> list[list[Word]]:
        """Lines ending at most two word heights above the value that reach its left edge."""
        x0, top, _, bottom = self.words[0].bbox
        height = bottom - top
        above = []
        for line in self.lines:
            left, line_top, right, line_bottom = union_box(line)
            close_above = (
                line_top < top
                and line_bottom <= top + 1
                and top - line_bottom < 2 * height
            )
            same_column = left <= x0 + 4 * height and right >= x0
            if close_above and same_column:
                above.append(line)
        return above


def locate(
    text: str,
    document: Document,
    labels: Sequence[str] = (),
    near: Location | None = None,
) -> Location | None:
    """Where `text` is printed: one word, or a run of words on one line. None when it is not on the page.

    When it is printed more than once, take the copy closest to `near` if given (the currency next
    to the total, not the one in a column header), else the copy with one of `labels` before it or
    just above it (the "Total" row, not an equal subtotal).

    On scanned pages, a value with no exact copy may match a copy with a few OCR misreads. That hit
    is marked as not matching, so its confidence stays low and the field goes to review.
    """
    value_words = len(text.split())
    matches = True
    hits = find_runs(
        pages=document.pages,
        matcher=lambda printed: same_text(printed=printed, read=text),
        value_words=value_words,
    )
    if not hits:
        matches = False
        scanned = [p for p in document.pages if p.source is Source.OCR]
        hits = find_runs(pages=scanned, matcher=close_to(text), value_words=value_words)
    if not hits:
        return None

    if near is not None:
        best = min(
            hits,
            key=lambda hit: (
                hit.page.number != near.page,
                box_distance(value_box(words=hit.words, text=text), near.bbox),
            ),
        )
    else:
        best = min(
            hits,
            key=lambda hit: (
                hit.label_rank(labels),
                hit.page.number,
                hit.words[0].bbox[1],
                hit.words[0].bbox[0],
            ),
        )
    return Location.of_words(
        page=best.page,
        words=best.words,
        text=text,
        method=Method.SEARCHED,
        matches=matches,
    )


def find_runs(pages: Sequence[Page], matcher: Matcher, value_words: int) -> list[Hit]:
    """Every shortest run of words on one line that `matcher` accepts, without neighbours it does not need."""
    hits: list[Hit] = []
    seen: set[tuple[int, int, int, int]] = set()
    for page in pages:
        lines = page_lines(page)
        for n, line in enumerate(lines):
            for start in range(len(line)):
                longest = min(start + value_words + MAX_EXTRA_WORDS, len(line))
                end = next(
                    (
                        e
                        for e in range(start + 1, longest + 1)
                        if matcher(joined(line[start:e]))
                    ),
                    None,
                )
                if end is None:
                    continue
                first, last = trim_run(line=line, start=start, end=end, matcher=matcher)
                if (page.number, n, first, last) not in seen:
                    seen.add((page.number, n, first, last))
                    hits.append(
                        Hit(
                            page=page,
                            lines=lines,
                            line=n,
                            start=first,
                            words=line[first:last],
                        )
                    )
    return hits


def trim_run(
    line: list[Word], start: int, end: int, matcher: Matcher
) -> tuple[int, int]:
    """Drop words at either end that the match does not need: "$ 2488.63" -> "2488.63"."""
    while end - start > 1 and matcher(joined(line[start + 1 : end])):
        start += 1
    while end - start > 1 and matcher(joined(line[start : end - 1])):
        end -= 1
    return start, end


def page_lines(page: Page) -> list[list[Word]]:
    """The page's words grouped into printed lines, in reading order."""
    lines: dict[tuple[int, int], list[Word]] = {}
    for word in page.words:
        lines.setdefault(word.line, []).append(word)
    return list(lines.values())


def has_label(words: Sequence[Word], labels: Sequence[str]) -> bool:
    """Whether the words contain one of `labels` as whole words, ignoring case and punctuation."""
    text = " ".join(re.sub(r"[^a-z]", " ", w.text.casefold()) for w in words)
    return any(re.search(rf"\b{re.escape(label)}\b", text) for label in labels)


# Boxes


def value_box(words: Sequence[Word], text: str) -> Box:
    """The words' box. A single word holding more than the value, like OCR's "$2,488.63" for "$",
    is cut to the value's share of its width, assuming equally wide characters."""
    value = text.strip().casefold()
    if len(words) == 1 and len(value) < len(words[0].text):
        word = words[0]
        i = word.text.casefold().find(value)
        if i >= 0:
            x0, y0, x1, y1 = word.bbox
            char_width = (x1 - x0) / len(word.text)
            return (x0 + char_width * i, y0, x0 + char_width * (i + len(value)), y1)
    return union_box(words)


def union_box(words: Sequence[Word]) -> Box:
    return (
        min(w.bbox[0] for w in words),
        min(w.bbox[1] for w in words),
        max(w.bbox[2] for w in words),
        max(w.bbox[3] for w in words),
    )


def box_distance(a: Box, b: Box) -> float:
    """Manhattan distance between box centres."""
    return (
        abs((a[0] + a[2]) - (b[0] + b[2])) / 2 + abs((a[1] + a[3]) - (b[1] + b[3])) / 2
    )


def joined(words: Sequence[Word]) -> str:
    return " ".join(w.text for w in words)


# Confidence


def field_confidence(location: Location | None, parsed: bool) -> float:
    """0..1 from checks code ran, never the model's own rating. Below 0.5 sends the field to review.

    0 when not found; 0.1 when it did not parse; 0.3 when the words do not say the read value;
    otherwise the words' OCR confidence, discounted for a search hit.
    """
    if location is None:
        return 0.0
    if not parsed:
        return 0.1
    if not location.matches:
        return 0.3
    if location.method is Method.SEARCHED:
        return SEARCH_DISCOUNT * location.word_confidence
    return location.word_confidence
