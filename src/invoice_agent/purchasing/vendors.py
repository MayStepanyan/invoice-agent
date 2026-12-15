"""Printed vendor name -> vendor table row: rapidfuzz as the baseline, Milvus vector search as the alternative.

Both indexes rank the vendor table the same way, so `evals.vendors` can compare them;
`VendorMatcher` decides whether the top one is trusted.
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

from invoice_agent.domain.invoice import normalize_vendor
from invoice_agent.purchasing.models import Vendor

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
# "Acme Ltd" vs "Acme Group Ltd" must be clearly apart, else a person picks.
MIN_MARGIN = 0.04
MAX_NAME_WORDS = 6  # longest vendor name, in words, that `find_in_text` tries
DIM = 256  # trigram vector size for Milvus


class VendorCandidate(BaseModel):
    vendor_id: str
    name: str
    score: float  # 0..1


class VendorMatch(BaseModel):
    """The trusted vendor, if any, and the top candidates a reviewer would choose from."""

    vendor: VendorCandidate | None
    candidates: list[VendorCandidate]


class VendorIndex(Protocol):
    def search(self, name: str, k: int = 3) -> list[VendorCandidate]: ...


def name_key(name: str) -> str:
    """The normalized name with legal suffixes abbreviated: what the indexes compare."""
    key = normalize_vendor(name)
    for long, short in EQUIVALENTS.items():
        key = re.sub(rf"\b{long}\b", short, key)
    return key


class VendorMatcher:
    """Accepts a vendor only when one candidate is both close and clearly ahead of the next."""

    def __init__(
        self,
        index: VendorIndex,
        min_score: float = MIN_SCORE,
        min_margin: float = MIN_MARGIN,
    ) -> None:
        self.index = index
        self.min_score = min_score
        self.min_margin = min_margin

    def match(self, name: str) -> VendorMatch:
        candidates = self.index.search(name)
        if not candidates:
            return VendorMatch(vendor=None, candidates=[])
        best = candidates[0]
        runner_up = candidates[1].score if len(candidates) > 1 else 0.0
        trusted = best.score >= self.min_score and best.score - runner_up >= self.min_margin
        return VendorMatch(vendor=best if trusted else None, candidates=candidates)

    def find_in_text(self, lines: Sequence[str]) -> VendorCandidate | None:
        """The vendor whose name is printed somewhere in `lines`, found before any model call.

        Every run of up to MAX_NAME_WORDS words is tried as a name. Close rivals are allowed only when
        their names sit inside the winner's: a page saying "Acme Group Ltd" also contains "Acme".
        """
        best: dict[str, VendorCandidate] = {}
        for line in lines:
            words = line.split()
            for i in range(len(words)):
                for j in range(i + 1, min(i + MAX_NAME_WORDS, len(words)) + 1):
                    for hit in self.index.search(" ".join(words[i:j])):
                        seen = best.get(hit.vendor_id)
                        if seen is None or hit.score > seen.score:
                            best[hit.vendor_id] = hit
        ranked = sorted(best.values(), key=lambda c: c.score, reverse=True)
        if not ranked or ranked[0].score < self.min_score:
            return None
        contenders = [c for c in ranked if c.score > ranked[0].score - self.min_margin]
        longest = max(contenders, key=lambda c: len(name_key(c.name)))
        if all(name_key(c.name) in name_key(longest.name) for c in contenders):
            return longest
        return None


class FuzzyVendorIndex:
    """Edit-distance ratio on the name keys: every name scored on every lookup."""

    def __init__(self, vendors: Sequence[Vendor]) -> None:
        self._vendors = list(vendors)
        self._keys = [name_key(v.name) for v in self._vendors]

    def search(self, name: str, k: int = 3) -> list[VendorCandidate]:
        hits = process.extract(name_key(name), self._keys, scorer=fuzz.ratio, limit=k)
        return [
            VendorCandidate(
                vendor_id=self._vendors[i].vendor_id,
                name=self._vendors[i].name,
                score=score / 100,
            )
            for _, score, i in hits
        ]


class MilvusVendorIndex:
    """Trigram vectors in Milvus Lite, searched by cosine similarity."""

    COLLECTION = "vendors"

    def __init__(self, vendors: Sequence[Vendor], path: str | Path) -> None:
        from pymilvus import MilvusClient  # slow import; only when chosen

        self._client = MilvusClient(str(path))
        if self._client.has_collection(self.COLLECTION):
            self._client.drop_collection(self.COLLECTION)
        self._client.create_collection(self.COLLECTION, dimension=DIM, metric_type="COSINE")
        self._client.insert(
            self.COLLECTION,
            [
                {
                    "id": i,
                    "vector": _trigram_vector(v.name),
                    "vendor_id": v.vendor_id,
                    "name": v.name,
                }
                for i, v in enumerate(vendors)
            ],
        )

    def search(self, name: str, k: int = 3) -> list[VendorCandidate]:
        hits = self._client.search(
            self.COLLECTION,
            data=[_trigram_vector(name)],
            limit=k,
            output_fields=["vendor_id", "name"],
        )[0]
        return [
            VendorCandidate(
                vendor_id=h["entity"]["vendor_id"],
                name=h["entity"]["name"],
                score=float(h["distance"]),
            )
            for h in hits
        ]


def _trigram_vector(name: str) -> list[float]:
    """Hashed character trigrams of the name key, unit length: cosine ~ shared trigrams.

    No embedding model: names are not prose, and spelling closeness is what matters here.
    """
    key = f"  {name_key(name)}  "
    vector = [0.0] * DIM
    for i in range(len(key) - 2):
        digest = hashlib.blake2b(key[i : i + 3].encode(), digest_size=4).digest()
        vector[int.from_bytes(digest) % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]
