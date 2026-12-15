"""Fuzzy vendor-name lookup: rapidfuzz as the baseline, Milvus vector search as the alternative.

Both rank the vendor table the same way, so `evals.vendors` can compare them; `identify` decides.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel
from rapidfuzz import fuzz, process

from invoice_agent.schema import normalize_vendor

# Spelled-out forms a vendor or OCR may print; folded so "Acme Limited" == "Acme Ltd".
EQUIVALENTS = {
    "limited": "ltd",
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "l l c": "llc",
    "p l c": "plc",
}
# Tuned on `evals.vendors` for rapidfuzz: the loosest pair with no wrong accept, plus headroom.
MIN_SCORE = 0.90  # below this the best candidate is not trusted
MIN_MARGIN = 0.04  # "Acme Ltd" vs "Acme Group Ltd" must be clearly apart, else a person picks


class Candidate(BaseModel):
    vendor_id: str
    name: str
    score: float  # 0..1


class VendorIndex(Protocol):
    def search(self, name: str, k: int = 3) -> list[Candidate]: ...


def fold(name: str) -> str:
    key = normalize_vendor(name)
    for long, short in EQUIVALENTS.items():
        key = re.sub(rf"\b{long}\b", short, key)
    return key


def identify(
    index: VendorIndex, name: str, min_score: float = MIN_SCORE, min_margin: float = MIN_MARGIN
) -> tuple[Candidate | None, list[Candidate]]:
    """The vendor if one candidate is both close and clearly ahead; always the top candidates."""
    candidates = index.search(name)
    if not candidates:
        return None, []
    best = candidates[0]
    runner_up = candidates[1].score if len(candidates) > 1 else 0.0
    if best.score >= min_score and best.score - runner_up >= min_margin:
        return best, candidates
    return None, candidates


MAX_NAME_WORDS = 6  # longest vendor name, in words, that `find_in_lines` tries


def find_in_lines(
    index: VendorIndex, lines: Sequence[str], min_score: float = MIN_SCORE, min_margin: float = MIN_MARGIN
) -> Candidate | None:
    """The vendor whose name is printed somewhere in `lines`, found before any model call.

    Every run of up to MAX_NAME_WORDS words is tried as a name. Close rivals are allowed only when
    their names sit inside the winner's: a page saying "Acme Group Ltd" also contains "Acme".
    """
    best: dict[str, Candidate] = {}
    for line in lines:
        words = line.split()
        for i in range(len(words)):
            for j in range(i + 1, min(i + MAX_NAME_WORDS, len(words)) + 1):
                for hit in index.search(" ".join(words[i:j])):
                    if hit.score > best.get(hit.vendor_id, hit).score or hit.vendor_id not in best:
                        best[hit.vendor_id] = hit
    ranked = sorted(best.values(), key=lambda c: c.score, reverse=True)
    if not ranked or ranked[0].score < min_score:
        return None
    contenders = [c for c in ranked if c.score > ranked[0].score - min_margin]
    longest = max(contenders, key=lambda c: len(fold(c.name)))
    if all(fold(c.name) in fold(longest.name) for c in contenders):
        return longest
    return None


class FuzzIndex:
    """Edit-distance ratio on the folded names: every name scored on every lookup."""

    def __init__(self, vendors: Sequence[tuple[str, str]]) -> None:
        self.ids = [vendor_id for vendor_id, _ in vendors]
        self.names = [name for _, name in vendors]
        self.keys = [fold(name) for name in self.names]

    def search(self, name: str, k: int = 3) -> list[Candidate]:
        hits = process.extract(fold(name), self.keys, scorer=fuzz.ratio, limit=k)
        return [Candidate(vendor_id=self.ids[i], name=self.names[i], score=score / 100) for _, score, i in hits]


DIM = 256


def trigram_vector(name: str) -> list[float]:
    """Hashed character trigrams of the folded name, unit length: cosine ~ shared trigrams.

    No embedding model: names are not prose, and spelling closeness is what matters here.
    """
    key = f"  {fold(name)}  "
    vector = [0.0] * DIM
    for i in range(len(key) - 2):
        digest = hashlib.blake2b(key[i : i + 3].encode(), digest_size=4).digest()
        vector[int.from_bytes(digest) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


class MilvusIndex:
    """Trigram vectors in Milvus Lite, searched by cosine similarity."""

    COLLECTION = "vendors"

    def __init__(self, vendors: Sequence[tuple[str, str]], path: str | Path) -> None:
        from pymilvus import MilvusClient  # slow import; only when chosen

        self.client = MilvusClient(str(path))
        if self.client.has_collection(self.COLLECTION):
            self.client.drop_collection(self.COLLECTION)
        self.client.create_collection(self.COLLECTION, dimension=DIM, metric_type="COSINE")
        self.client.insert(
            self.COLLECTION,
            [
                {"id": i, "vector": trigram_vector(name), "vendor_id": vendor_id, "name": name}
                for i, (vendor_id, name) in enumerate(vendors)
            ],
        )

    def search(self, name: str, k: int = 3) -> list[Candidate]:
        hits = self.client.search(
            self.COLLECTION, data=[trigram_vector(name)], limit=k, output_fields=["vendor_id", "name"]
        )[0]
        return [
            Candidate(vendor_id=h["entity"]["vendor_id"], name=h["entity"]["name"], score=float(h["distance"]))
            for h in hits
        ]
