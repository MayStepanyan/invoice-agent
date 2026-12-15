"""Release gate for a prompt version: compare two extraction run files field by field.

    uv run python -m evals.compare data/runs/<released run>.jsonl data/runs/<candidate run>.jsonl

Exits 1 when the candidate's share of correct or located values drops on any field, or its share of valid
invoices drops; see the release rule in `invoice_agent.reading.prompts`. Both runs must cover the same invoices.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from evals.extraction import FIELDS

METRICS = ("correct", "located")


def load_run(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def shares(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Keys like "total_amount correct", plus "valid invoice" when the run builds invoices."""
    out = {
        f"{field} {metric}": sum(r["fields"][field][metric] for r in rows) / len(rows)
        for field in FIELDS
        for metric in METRICS
    }
    if all(r["valid"] is not None for r in rows):
        out["valid invoice"] = sum(r["valid"] for r in rows) / len(rows)
    return out


def regressions(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> list[str]:
    """What got worse, as lines to print; empty means the candidate may ship.

    Raises:
        ValueError: The runs cover different invoices, so their shares are not comparable.
    """
    if sorted(r["doc_id"] for r in base) != sorted(r["doc_id"] for r in candidate):
        raise ValueError("runs cover different invoices")
    before, after = shares(base), shares(candidate)
    found = [
        f"{key}: {before[key]:.1%} -> {after.get(key, 0.0):.1%}" for key in before if after.get(key, 0.0) < before[key]
    ]
    by_id = {r["doc_id"]: r for r in base}
    for row in candidate:
        for field in FIELDS:
            for metric in METRICS:
                if by_id[row["doc_id"]]["fields"][field][metric] and not row["fields"][field][metric]:
                    found.append(f"  {row['doc_id']} {field} no longer {metric}: {row['fields'][field]['predicted']!r}")
    return found


def table(base: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> str:
    before, after = shares(base), shares(candidate)
    names = (
        base[0].get("prompt_version", "?"),
        candidate[0].get("prompt_version", "?"),
    )
    lines = [f"{'':<24}{names[0]:>10}{names[1]:>10}"]
    lines += [f"{key:<24}{before[key]:>10.1%}{after.get(key, 0.0):>10.1%}" for key in before]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path, help="run of the released version")
    parser.add_argument("candidate", type=Path, help="run of the new version")
    args = parser.parse_args()
    base, candidate = load_run(args.base), load_run(args.candidate)
    print(table(base, candidate))
    if found := regressions(base, candidate):
        print("REGRESSION:\n" + "\n".join(found))
        sys.exit(1)
    print("no regression")


if __name__ == "__main__":
    main()
