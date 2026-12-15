"""A reviewer that answers the graph's interrupts from the ground-truth labels.

It fixes the first misread field, then decides as the label says: approve what should have been
auto-approved, reject the rest. Its corrections are what vendor memory learns from.
"""

from __future__ import annotations

from typing import Any

from evals.extraction import FIELDS, matches

NAME = "label-reviewer"


def read_text(fields: dict[str, Any] | None, field: str) -> str | None:
    """The read text of a field from a review request, whether it holds an Invoice or raw text."""
    value = (fields or {}).get(field)
    return value.get("text") if isinstance(value, dict) else value


def misread(record: dict[str, Any], fields: dict[str, Any] | None) -> list[str]:
    """Fields whose read text does not mean the labelled value."""
    wrong = []
    for field in FIELDS:
        label = record["fields"].get(field)
        expected = label["value"] if label and label.get("text") else None
        if not matches(field, read_text(fields, field), expected):
            wrong.append(field)
    return wrong


def answer(record: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    """One resume answer for an interrupt on the invoice `record` describes."""
    for field in misread(record, request["fields"]):
        label = record["fields"].get(field)
        if label is None:  # read a value the invoice does not print; there is no "clear" action
            continue
        if field == "po_number" and record["expected"]["po_number"]:
            return {"action": "pick_po", "reviewer": NAME, "value": record["expected"]["po_number"]}
        return {"action": "correct", "reviewer": NAME, "field": field, "value": label["text"]}
    action = "approve" if record["expected"]["decision"] == "auto_approve" else "reject"
    return {"action": action, "reviewer": NAME}
