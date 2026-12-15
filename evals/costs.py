"""Cost and latency per invoice from extraction run files, next to field accuracy.

    uv run python -m evals.costs data/runs/extraction_dev_v2_*.jsonl data/runs/extraction_dev_plain_*.jsonl

Cost is the API list price of each call's tokens. Latency is the invoice's wall time, PDF load and OCR
included, so the pipeline and the plain call are timed the same way.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, NamedTuple

from evals.compare import load_run
from evals.extraction import FIELDS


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(report([summarize(load_run(path)) for path in args.runs]))


if __name__ == "__main__":
    main()
