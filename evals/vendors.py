"""Vendor-name matching: rapidfuzz vs Milvus on printed-name variants and on names not in the table.

    uv run python -m evals.vendors

A wrong accept sends an invoice to another vendor's POs, so it is the number that matters; an
abstain only costs a review.
"""

from __future__ import annotations

import argparse
import random
import re
import sqlite3
import tempfile
import time
from pathlib import Path

from invoice_agent.purchasing import (
    FuzzyVendorIndex,
    MilvusVendorIndex,
    Vendor,
    VendorIndex,
    VendorMatcher,
)

SPELLED = {"Ltd": "Limited", "Inc": "Incorporated", "LLC": "L.L.C.", "PLC": "P.L.C."}
OCR = [("o", "0"), ("l", "1"), ("rn", "m"), ("e", "c"), ("S", "5"), ("I", "l")]
INFIXES = ["Holdings", "International", "Services", "Partners", "Supplies"]


def variants(name: str, rng: random.Random) -> dict[str, str]:
    """Ways the same vendor's name gets printed or read; only the ones that change the name."""
    out = {
        "upper": name.upper(),
        "no punctuation": re.sub(r"[^\w\s]", " ", name),
        "ampersand": name.replace(" and ", " & "),
        "spelled suffix": re.sub(r"\b(Ltd|Inc|LLC|PLC)\b", lambda m: SPELLED[m[1]], name),
        "trailing period": name + ".",
    }
    i = rng.randrange(1, len(name))
    out["typo"] = name[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + name[i + 1 :]
    pairs = [(a, b) for a, b in OCR if a in name]
    if pairs:
        a, b = rng.choice(pairs)
        out["ocr"] = name.replace(a, b, 1)
    return {k: v for k, v in out.items() if v != name}


def unknown_names(names: list[str], rng: random.Random, n: int) -> list[tuple[str, str]]:
    """Names that are not in the table: new infixes on real names, and recombined surnames."""
    taken = {name.casefold() for name in names}
    surnames = sorted({w for name in names for w in re.split(r"[\s,'-]+", name) if w.istitle() and len(w) > 3})
    out: list[tuple[str, str]] = []
    while len(out) < n:
        if rng.random() < 0.5:
            words = rng.choice(names).split()
            candidate = " ".join([*words[:-1], rng.choice(INFIXES), words[-1]])
            kind = "near-duplicate"
        else:
            candidate = f"{rng.choice(surnames)}-{rng.choice(surnames)}"
            kind = "unrelated"
        if candidate.casefold() not in taken:
            out.append((kind, candidate))
    return out


def evaluate(index: VendorIndex, queries: list[tuple[str, str, str | None]], **limits: float) -> dict[str, float]:
    right = wrong = abstain = in_top3 = 0
    matcher = VendorMatcher(index, **limits)
    start = time.perf_counter()
    for _, query, truth in queries:
        match = matcher.match(query)
        best, candidates = match.vendor, match.candidates
        if truth and truth in {c.vendor_id for c in candidates}:
            in_top3 += 1
        if best is None:
            abstain += 1
        elif best.vendor_id == truth:
            right += 1
        else:
            wrong += 1
    elapsed = time.perf_counter() - start
    known = sum(1 for _, _, t in queries if t)
    return {
        "right": right,
        "wrong": wrong,
        "abstain": abstain,
        "top3_recall": in_top3 / known if known else 0.0,
        "ms_per_query": 1000 * elapsed / len(queries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=Path("data/synthetic/purchasing.sqlite"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Plain sqlite3: PurchasingDB would add the agent's tables to the frozen file.
    with sqlite3.connect(args.db) as db:
        rows = db.execute("SELECT vendor_id, name, currency FROM vendors ORDER BY vendor_id")
        vendors = [Vendor(vendor_id=r[0], name=r[1], currency=r[2]) for r in rows]
    rng = random.Random(args.seed)
    queries: list[tuple[str, str, str | None]] = []
    for v in vendors:
        queries.append(("exact", v.name, v.vendor_id))
        queries += [(kind, text, v.vendor_id) for kind, text in variants(v.name, rng).items()]
    queries += [(kind, text, None) for kind, text in unknown_names([v.name for v in vendors], rng, n=len(vendors))]

    with tempfile.TemporaryDirectory() as tmp:
        indexes: dict[str, VendorIndex] = {
            "rapidfuzz": FuzzyVendorIndex(vendors),
            "milvus": MilvusVendorIndex(vendors, Path(tmp) / "vendors.db"),
        }
        kinds = sorted({k for k, _, _ in queries})
        print("loosest limits with no wrong accept (min_score, min_margin -> right, abstain)")
        for label, index in indexes.items():
            best = None
            for score in [x / 100 for x in range(50, 100)]:
                for margin in (0.0, 0.02, 0.04, 0.08):
                    r = evaluate(index, queries, min_score=score, min_margin=margin)
                    if r["wrong"] == 0 and (best is None or r["right"] > best[2]):
                        best = (score, margin, r["right"], r["abstain"])
            print(f"  {label:<10} {best}")
        print()
        print(f"{len(vendors)} vendors, {len(queries)} queries\n")
        print(f"{'':<12}{'right':>7}{'wrong':>7}{'abstain':>9}{'top-3':>8}{'ms/q':>8}")
        for label, index in indexes.items():
            r = evaluate(index, queries)
            print(
                f"{label:<12}{r['right']:>7}{r['wrong']:>7}{r['abstain']:>9}{r['top3_recall']:>8.1%}{r['ms_per_query']:>8.2f}"
            )
        print("\nwrong accepts by kind of query")
        print(f"{'':<18}" + "".join(f"{k:>12}" for k in indexes))
        for kind in kinds:
            group = [q for q in queries if q[0] == kind]
            cells = "".join(f"{evaluate(i, group)['wrong']:>12}" for i in indexes.values())
            print(f"{kind:<18}{cells}   (n={len(group)})")
        print("\nabstains by kind of query")
        for kind in kinds:
            group = [q for q in queries if q[0] == kind and q[2]]
            if group:
                cells = "".join(f"{evaluate(i, group)['abstain']:>12}" for i in indexes.values())
                print(f"{kind:<18}{cells}   (n={len(group)})")


if __name__ == "__main__":
    main()
