"""Compare extraction run files: accuracy, cost and latency per run, and a release gate.

    uv run python -m evals.runs data/runs/<released>.jsonl data/runs/<candidate>.jsonl

The first run is the baseline. Exits 1 when a later run gets a field less often correct or located, or
builds fewer valid invoices, on the same invoices: the release rule in `invoice_agent.reading.prompts`.
Cost is the list price of each call's tokens; latency is the invoice's wall time, PDF load and OCR included.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, NamedTuple

from invoice_agent.domain.invoice import INVOICE_FIELDS as FIELDS


def load_run(path: Path) -> list[dict[str, Any]]:
    """Rows of one extraction run file."""
    return [json.loads(line) for line in path.open(encoding="utf-8")]


METRICS = ("correct", "located")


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


class Price(NamedTuple):
    """US dollars per million tokens; the long rates apply to the whole call once its prompt passes `long_from`."""

    input: float
    output: float
    long_input: float
    long_output: float
    long_from: int


# From the claude-api skill's model table (cached 2026-11-03); check it again before quoting a number.
PRICES = {"claude-haiku-5-5": Price(input=0.10, output=0.50, long_input=0.50, long_output=2.50, long_from=100_000)}


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Dollars for one call.

    Raises:
        KeyError: No price for `model`; add it to PRICES rather than guess.
    """
    price = PRICES[model]
    long = input_tokens > price.long_from
    rate_in, rate_out = (price.long_input, price.long_output) if long else (price.input, price.output)
    return (input_tokens * rate_in + output_tokens * rate_out) / 1_000_000


def invoice_cost(row: dict[str, Any]) -> float:
    """Dollars spent on one invoice's model calls."""
    return sum(call_cost(c["model"], c["input_tokens"], c["output_tokens"]) for c in row["calls"])


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks, as numpy's default."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One run's line of the report.

    Raises:
        ValueError: The run predates usage logging.
    """
    if any("calls" not in r for r in rows):
        raise ValueError("run has no usage; rerun it with the current evals.extraction")
    seconds = [r["seconds"] for r in rows]
    return {
        "version": rows[0]["prompt_version"],
        "n": len(rows),
        "accuracy": sum(r["fields"][f]["correct"] for r in rows for f in FIELDS) / (len(rows) * len(FIELDS)),
        "cost": sum(invoice_cost(r) for r in rows) / len(rows),
        "input_tokens": sum(c["input_tokens"] for r in rows for c in r["calls"]) / len(rows),
        "output_tokens": sum(c["output_tokens"] for r in rows for c in r["calls"]) / len(rows),
        "p50": percentile(seconds, 0.5),
        "p95": percentile(seconds, 0.95),
    }


def report(summaries: list[dict[str, Any]]) -> str:
    """One line per run: accuracy, cost, tokens, latency."""
    lines = [
        f"{'run':<10}{'n':>4}{'field acc':>11}{'$/invoice':>12}{'in tok':>9}{'out tok':>9}{'p50 s':>8}{'p95 s':>8}"
    ]
    for s in summaries:
        lines.append(
            f"{s['version']:<10}{s['n']:>4}{s['accuracy']:>11.1%}{s['cost']:>12.5f}"
            f"{s['input_tokens']:>9.0f}{s['output_tokens']:>9.0f}{s['p50']:>8.1f}{s['p95']:>8.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Print one line per run; exit 1 if any run regresses against the first."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="baseline first")
    args = parser.parse_args()
    runs = [load_run(path) for path in args.runs]
    print(report([summarize(rows) for rows in runs]))
    failed = False
    for path, rows in zip(args.runs[1:], runs[1:], strict=True):
        if sorted(r["doc_id"] for r in rows) != sorted(r["doc_id"] for r in runs[0]):
            print(f"{path.name}: other invoices than the baseline, so no regression check")
        elif found := regressions(runs[0], rows):
            print(f"REGRESSION in {path.name}:\n" + "\n".join(found))
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
