"""Decision quality of the graph on the synthetic set: wrong auto-approvals, escalation rate, reasons.

    uv run python -m evals.matching --split dev                   # fields from the labels: no API calls
    uv run python -m evals.matching --split dev --source extract  # real extraction, two calls per invoice

Invoices run in each vendor's date order on a copy of the purchasing database, so duplicates and used-up POs see
the earlier invoices. An interrupt counts as the decision `review`; nobody answers it here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tracers.langchain import wait_for_all_tracers

from invoice_agent.agent import (
    InvoiceState,
    InvoiceWorkflow,
    memory_checkpointer,
    new_invoice,
)
from invoice_agent.domain.invoice import INVOICE_FIELDS
from invoice_agent.reading.llm import RawFields
from invoice_agent.reading.locate import LocateMethod, Location
from invoice_agent.reading.reader import Extraction


def from_labels(record: dict[str, Any], data: Path) -> InvoiceState:
    """Input state carrying the labelled fields, as a perfect reader would return them."""
    fields = record["fields"]
    raw = RawFields(**{name: fields[name]["text"] if name in fields else None for name in INVOICE_FIELDS})
    locations: dict[str, Location | None] = {
        name: Location(
            page=fields[name]["page"],
            bbox=fields[name]["bbox"],
            word_confidence=1.0,
            method=LocateMethod.CITED,
            matches=True,
        )
        for name in INVOICE_FIELDS
        if name in fields
    }
    state = new_invoice(record["doc_id"], data / record["file"])
    state.extraction = Extraction(raw=raw, citations=None, locations=locations)
    return state


def score(record: dict[str, Any], output: Any) -> dict[str, Any]:
    """One run-file row: the agent's decision against the label."""
    expected = record["expected"]
    if output.interrupts:
        decision, reason, po = "review", output.interrupts[0].value["reason"], None
    else:
        decision, reason, po = "auto_approve", None, output.value.po_number
    approved = decision == "auto_approve"
    return {
        "doc_id": record["doc_id"],
        "kind": record["kind"],
        "held_out": bool(record.get("held_out")),
        "severity": (record.get("degradation") or {}).get("severity", "none"),
        "case": expected["case"],
        "expected": expected["decision"],
        "expected_reason": expected["reason"],
        "expected_po": expected["po_number"],
        "decision": decision,
        "reason": reason,
        "po_number": po,
        # Approving a bad invoice, or a good one against the wrong PO, both pay the wrong thing.
        "wrong_approval": approved and (expected["decision"] != "auto_approve" or po != expected["po_number"]),
        "correct": decision == expected["decision"] and (not approved or po == expected["po_number"]),
        "reason_correct": decision == "review" and reason == expected["reason"],
    }


def report(rows: list[dict[str, Any]]) -> str:
    """Every row that disagrees with its label."""
    lines = [summary(rows)]
    for label, key in [
        ("held out (test-only cases)", "held_out"),
        ("scan severity", "severity"),
        ("kind", "kind"),
    ]:
        groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        if len(groups) > 1:
            lines.append(f"\nby {label}")
            for value, group in sorted(groups.items(), key=lambda kv: str(kv[0])):
                lines.append(
                    f"  {value!s:<10} n={len(group):<5} wrong approvals {sum(r['wrong_approval'] for r in group):<3}"
                    f" decisions {sum(r['correct'] for r in group) / len(group):.1%}"
                )
    return "\n".join(lines)


def summary(rows: list[dict[str, Any]]) -> str:
    """Headline numbers, then breakdowns by split, held-out and scan severity."""
    n = len(rows)
    escalated = sum(r["decision"] == "review" for r in rows)
    should_review = [r for r in rows if r["expected"] == "review"]
    lines = [
        f"wrong auto-approvals  {sum(r['wrong_approval'] for r in rows)}",
        f"escalation rate       {escalated / n:.1%} ({escalated}/{n}; labels say {len(should_review) / n:.1%})",
        f"decision accuracy     {sum(r['correct'] for r in rows) / n:.1%}",
    ]
    if should_review:
        right = sum(r["reason_correct"] for r in should_review)
        lines.append(f"reason accuracy       {right / len(should_review):.1%} of expected reviews")
    lines.append("")
    lines.append(f"{'case':<22}{'n':>4}{'correct':>9}  agent's reasons")
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    for case, group in sorted(by_case.items()):
        reasons = Counter(r["reason"] or "approved" for r in group)
        lines.append(
            f"{case:<22}{len(group):>4}{sum(r['correct'] for r in group):>9}  "
            + ", ".join(f"{k} {v}" for k, v in reasons.most_common())
        )
    return "\n".join(lines)


def main() -> None:
    """Run the graph over a split and write a run file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="dev")
    parser.add_argument("--source", choices=["labels", "extract"], default="labels")
    parser.add_argument("--out", type=Path, default=Path("data/runs"))
    args = parser.parse_args()

    records = [json.loads(line) for line in (args.data / "labels.jsonl").open(encoding="utf-8")]
    records = [r for r in records if args.split in ("all", r["split"])]
    records.sort(key=lambda r: (r["vendor_id"], r["seq"]))

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "purchasing.sqlite"
        shutil.copy(args.data / "purchasing.sqlite", db)  # the frozen copy is never written
        graph = InvoiceWorkflow.create(db).compile(checkpointer=memory_checkpointer())
        rows = []
        for record in records:
            if args.source == "labels":
                state = from_labels(record, args.data)
            else:
                state = new_invoice(record["doc_id"], args.data / record["file"])
            config = {
                "configurable": {"thread_id": record["doc_id"]},
                "run_name": f"invoice {record['doc_id']}",
                "metadata": {
                    "eval": "matching",
                    "split": args.split,
                    "source": args.source,
                },
            }
            output = graph.invoke(state, config, version="v2")
            rows.append(score(record, output))
            row = rows[-1]
            print(
                f"{row['doc_id']}: {row['decision']} {row['reason'] or row['po_number']}"
                f"{'' if row['correct'] else '  <- expected ' + (row['expected_reason'] or row['expected'])}"
            )

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"matching_{args.split}_{args.source}_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print()
    print(report(rows))
    print(f"-> {out}")
    wait_for_all_tracers()  # traces export in the background; exiting first drops the last ones


if __name__ == "__main__":
    main()
