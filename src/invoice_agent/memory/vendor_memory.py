"""Long-term vendor memory: where each vendor prints a field, learned from reviewer corrections.

A hint is the label printed next to a field's right value on this vendor's invoices, e.g.
po_number after "PO #", not after "Our order no.". Each correction is an observation under the
hint for the label it points to; a hint reaches the read prompt only after PROMOTE_AFTER
consistent corrections, and drops out again when corrections pointing elsewhere or a person's
veto lower it. Hints only go into the prompt: validation and matching still run on every read.
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel

from invoice_agent.reading.document import Box, Document, Page, Word
from invoice_agent.reading.locate import FIELD_LABELS, search_field

PROMOTE_AFTER = 3  # consistent corrections before a hint is served
MIN_CONFIDENCE = 0.75  # below this a promoted hint is demoted: 3 for vs 1 against still passes
MAX_LABEL_WORDS = 4
LABEL_GAP = 1.5  # word heights; a wider gap ends the label phrase, as between table columns
DEFAULT_STORE = "data/agent/memory.sqlite"

HintStatus = Literal["candidate", "promoted", "demoted", "disabled"]


class Observation(BaseModel):
    """One reviewer correction: the source that makes a hint traceable."""

    doc_id: str
    reviewer: str
    at: str
    wrong: str | None  # what the extractor read
    corrected: str
    avoid: str | None  # label next to the wrong value, when it was printed


class Hint(BaseModel):
    """Where one vendor prints one field, with the corrections behind it."""

    field: str
    anchor: str  # the label as printed, e.g. "PO #"
    observations: list[Observation] = []
    confirmations: list[str] = []  # doc_ids approved without a correction while this hint was served
    confidence: float = 0.0
    status: HintStatus = "candidate"
    promoted_at: str | None = None
    disabled: str | None = None  # why a person turned it off

    @property
    def key(self) -> str:
        return f"{self.field}:{label_key(self.anchor)}"

    @property
    def avoid(self) -> str | None:
        """The label reviewers most often corrected away from."""
        labels = Counter(o.avoid for o in self.observations if o.avoid and label_key(o.avoid) != label_key(self.anchor))
        return labels.most_common(1)[0][0] if labels else None

    def render(self) -> str:
        line = f'- {self.field}: the value printed next to "{self.anchor}"'
        if avoid := self.avoid:
            line += f', not the one next to "{avoid}"'
        return f"{line} ({len(self.observations)} reviewer corrections)"


class VendorMemory:
    """Hints per vendor in a LangGraph store, one namespace per vendor."""

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    @classmethod
    def open(cls, path: str | Path = DEFAULT_STORE) -> VendorMemory:
        """A store that outlives the process; `langgraph dev` brings its own instead."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        return cls(store)

    # Reading

    def hints(self, vendor_id: str) -> list[Hint]:
        """All of the vendor's hints, whatever their status."""
        items = self.store.search(_namespace(vendor_id), limit=1000)
        return [Hint.model_validate(item.value) for item in items]

    def served_hints(self, vendor_id: str) -> list[Hint]:
        """Promoted hints, the best-supported one per field."""
        best: dict[str, Hint] = {}
        for hint in self.hints(vendor_id):
            current = best.get(hint.field)
            if hint.status == "promoted" and (current is None or len(hint.observations) > len(current.observations)):
                best[hint.field] = hint
        return sorted(best.values(), key=lambda h: h.field)

    @staticmethod
    def prompt_notes(hints: Sequence[Hint]) -> str | None:
        return "\n".join(h.render() for h in hints) or None

    # Writing

    def observe(
        self,
        vendor_id: str,
        document: Document,
        doc_id: str,
        field: str,
        wrong: str | None,
        corrected: str,
        reviewer: str,
    ) -> Hint | None:
        """Record a correction under the label printed next to the corrected value.

        None when that value or its label is not on the page: there is nothing to point the reader at.
        """
        anchor = _label_near(document, corrected, field)
        if anchor is None:
            return None
        observation = Observation(
            doc_id=doc_id,
            reviewer=reviewer,
            at=_now(),
            wrong=wrong,
            corrected=corrected,
            avoid=_label_near(document, wrong, field) if wrong else None,
        )
        hints = {h.key: h for h in self.hints(vendor_id) if h.field == field}
        for hint in hints.values():  # a doc's latest correction replaces its earlier one
            hint.observations = [o for o in hint.observations if o.doc_id != doc_id]
        target = Hint(field=field, anchor=anchor)
        target = hints.setdefault(target.key, target)
        target.anchor = anchor
        target.observations.append(observation)
        self._save(vendor_id, hints.values())
        return target

    def confirm(self, vendor_id: str, fields: Iterable[str], doc_id: str) -> None:
        """Count an approved invoice whose hinted fields needed no correction."""
        for field in set(fields):
            hints = [h for h in self.hints(vendor_id) if h.field == field]
            for hint in hints:
                if hint.status == "promoted" and doc_id not in hint.confirmations:
                    hint.confirmations.append(doc_id)
            self._save(vendor_id, hints)

    def disable(self, vendor_id: str, field: str, anchor: str, reason: str) -> None:
        """A person's veto: the hint stays for the record but is never served again."""
        hints = [h for h in self.hints(vendor_id) if h.field == field]
        for hint in hints:
            if label_key(hint.anchor) == label_key(anchor):
                hint.disabled = reason
        self._save(vendor_id, hints)

    def remove(self, vendor_id: str, field: str, anchor: str) -> None:
        self.store.delete(_namespace(vendor_id), Hint(field=field, anchor=anchor).key)

    def _save(self, vendor_id: str, hints: Iterable[Hint]) -> None:
        """Rescore one field's hints together: each one's corrections count against the others."""
        hints = list(hints)
        for hint in hints:
            against = sum(len(h.observations) for h in hints if h is not hint)
            support = len(hint.observations) + len(hint.confirmations)
            hint.confidence = round(support / (support + against), 3) if support else 0.0
            hint.status = _status(hint)
            if hint.status == "promoted" and hint.promoted_at is None:
                hint.promoted_at = _now()
            if hint.observations or hint.confirmations:
                self.store.put(_namespace(vendor_id), hint.key, hint.model_dump())
            else:
                self.store.delete(_namespace(vendor_id), hint.key)


def _namespace(vendor_id: str) -> tuple[str, ...]:
    return ("vendor_memory", vendor_id)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _status(hint: Hint) -> HintStatus:
    if hint.disabled:
        return "disabled"
    if len(hint.observations) >= PROMOTE_AFTER and hint.confidence >= MIN_CONFIDENCE:
        return "promoted"
    return "demoted" if hint.promoted_at else "candidate"


# Labels on the page


def label_key(text: str) -> str:
    """Letters only, lowercased: "PO #:" and "P.O." on two scans of one layout stay one hint."""
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def _label_near(document: Document, value: str, field: str) -> str | None:
    location = search_field(text=value, document=document, labels=FIELD_LABELS.get(field, ()))
    if location is None:
        return None
    return label_next_to(document.pages[location.page - 1], location.bbox)


def label_next_to(page: Page, bbox: Box) -> str | None:
    """The words printed just left of `bbox` on its row, else on the row just above it."""
    x0, y0, x1, y1 = bbox
    height = y1 - y0
    middle = (y0 + y1) / 2
    left = [w for w in page.words if w.bbox[2] <= x0 + 1 and w.bbox[1] <= middle <= w.bbox[3]]
    if phrase := _label_phrase(sorted(left, key=lambda w: w.bbox[0])):
        return phrase
    above = [
        w
        for w in page.words
        if w.bbox[3] <= y0 + 1 and y0 - w.bbox[3] < 2 * height and w.bbox[2] > x0 - 4 * height and w.bbox[0] < x1
    ]
    if not above:
        return None
    row = max(w.bbox[3] for w in above)
    return _label_phrase(sorted((w for w in above if row - w.bbox[3] < height / 2), key=lambda w: w.bbox[0]))


def _label_phrase(words: Sequence[Word]) -> str | None:
    """The run of words ending nearest the value.

    Symbols next to it ("$") are skipped, and a column-wide gap ends the run.
    """
    words = list(words)
    while words and not re.search(r"[A-Za-z]", words[-1].text):
        words.pop()
    if not words:
        return None
    run = [words.pop()]
    while words and len(run) < MAX_LABEL_WORDS:
        word, first = words[-1], run[0]
        height = first.bbox[3] - first.bbox[1]
        if first.bbox[0] - word.bbox[2] > LABEL_GAP * height:
            break
        run.insert(0, words.pop())
    while not re.search(r"[A-Za-z]", run[0].text):  # OCR reads a rule or bullet as "—"
        run.pop(0)
    return " ".join(w.text for w in run).rstrip(":").strip() or None
