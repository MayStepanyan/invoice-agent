"""Generate the synthetic invoice set: scanned PDFs, field labels, expected decisions and the purchasing database.

    uv run --group synthetic python -m synthetic.generate --vendors 10 --per-vendor 8 --out data/synthetic_v2
    uv run --group synthetic python -m synthetic.generate --vendors 50 --per-vendor 20 --out data/synthetic_eval_v2

formfill's layout step drives the installed Google Chrome.

Writes to --out (default data/synthetic):
    layouts/        one formfill layout per vendor
    filled/         formfill output: digital PDFs and ground truth
    invoices/       {doc_id}.pdf, the agent's input: digital PDFs (text layer) and image-only scans
    labels.jsonl    per invoice: fields with value, printed text and box, expected decision, split, degradation
    purchasing.sqlite  vendors, purchase orders, tolerance config

Test-split vendors also get held-out kinds (`held_out: true` on their records): PO typos that drop or
add a digit or print letters for digits, a near-number decoy with no real PO, and "awful" scans.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from formfill import Chrome, DocumentTruth, FieldTruth, Filler, Pack, Template

from synthetic import purchasing, scans
from synthetic.policy import printed_po
from synthetic.purchasing import CASES, REPRINTED, Invoice
from synthetic.reprint import reprint
from synthetic.vendors import Vendor, make_distractors, make_vendors

PACK = Path(__file__).parent / "pack"
LABEL_KEYS = [
    "po_number",
    "invoice_number",
    "vendor_name",
    "currency",
    "total_amount",
    "subtotal",
    "tax_amount",
    "invoice_date",
    "vendor_tax_id",
    "vendor_order_ref",
]


@dataclass
class Doc:
    """One generated invoice before it is written out."""

    truth: DocumentTruth
    digital: bool
    vendor_index: int
    vendor: Vendor

    @property
    def kind(self) -> str:
        """Digital or scanned."""
        return "digital" if self.digital else "scanned"

    @property
    def original_id(self) -> str:
        """The doc id a duplicate resubmits."""
        return self.truth.doc_id.removesuffix("_dup")

    @property
    def is_duplicate(self) -> bool:
        """Whether this is a resubmission."""
        return self.original_id != self.truth.doc_id

    @property
    def held_out_vendor(self) -> bool:
        """Test-split vendors may draw held-out cases."""
        return split_of(self.vendor_index) == "test"

    def field(self, key: str) -> FieldTruth | None:
        """Ground truth of one field, or None if not printed."""
        return next((f for f in self.truth.fields if f.key == key), None)


def split_of(vendor_index: int) -> str:
    """Split by vendor, so dev and test layouts are never seen in train."""
    return {3: "dev", 4: "test"}.get(vendor_index % 5, "train")


def make_layouts(vendors: list[Vendor], seed: int, out: Path) -> list[Path]:
    """One formfill layout per vendor, pinned to its name as the vendor prints it and to its locale."""
    pack = Pack.load(PACK)
    pack.data["vendors"] = [v.as_dict() | {"name": v.name_on_invoice} for v in vendors]
    with Chrome() as chrome:
        for i, vendor in enumerate(vendors):
            only = {"vendor": [i], "locale": [vendor.locale]}
            (result,) = pack.make(1, seed=seed * 100_003 + i, out=out, chrome=chrome, only=only)
            if result.record["overlaps"]:
                print(f"warning: {vendor.vendor_id} layout overlaps: {result.record['overlaps']}")
    return Template.find([out])


def fill_documents(args: argparse.Namespace, vendors: list[Vendor], templates: list[Path], filled: Path) -> list[Doc]:
    """Fill every layout `--per-vendor` times; keep `--digital` of them as digital PDFs, the rest get scanned."""
    by_layout = {f"{i:03d}": (i, v) for i, v in enumerate(vendors)}
    filler = Filler(filled, images=False)  # scans are rendered by `scans`, not by formfill
    pick = random.Random(args.seed)
    docs, mismatches = [], 0
    for document in filler.fill_many(templates, n=args.per_vendor, seed=args.seed, workers=args.workers):
        mismatches += bool(document.readback_mismatches)
        index, vendor = by_layout[document.truth.template[:3]]
        docs.append(Doc(truth=document.truth, digital=pick.random() < args.digital, vendor_index=index, vendor=vendor))
    if mismatches:
        print(f"warning: {mismatches} documents have read-back mismatches; see {filled / 'manifest.jsonl'}")
    return docs


def pick_duplicates(docs: list[Doc], share: float, seed: int) -> list[Doc]:
    """A random `share` of the documents sent again, always as a scan."""
    rng = random.Random(seed)
    return [
        Doc(
            truth=doc.truth.model_copy(update={"doc_id": f"{doc.truth.doc_id}_dup"}),
            digital=False,
            vendor_index=doc.vendor_index,
            vendor=doc.vendor,
        )
        for doc in rng.sample(docs, round(len(docs) * share))
    ]


def invoice_of(doc: Doc) -> Invoice:
    """What the purchasing planter needs from one filled document."""
    po, number = doc.field("po_number"), doc.field("invoice_number")
    total, issued = doc.field("total_amount"), doc.field("invoice_date")
    assert number and total and issued
    return Invoice(
        doc_id=doc.truth.doc_id,
        vendor=doc.vendor,
        po_number=printed_po(po.text) if po else None,
        po_text=po.text if po else "",
        invoice_number=str(number.raw),
        total=Decimal(str(total.raw)).quantize(Decimal("0.01")),
        issued_on=date.fromisoformat(str(issued.raw)),
        held_out=doc.held_out_vendor,
        duplicate_of=doc.original_id if doc.is_duplicate else None,
    )


def apply_reprints(docs: list[Doc], reprints: dict[str, str], filled: Path) -> None:
    """Print the planted PO typos into the digital PDFs; duplicates share their original's PDF."""
    boxes = {}
    for doc in docs:
        if doc.truth.doc_id in reprints and not doc.is_duplicate:
            f = doc.field("po_number")
            assert f is not None
            boxes[doc.truth.doc_id] = reprint(
                filled / "pdfs" / f"{doc.truth.doc_id}.pdf", f, reprints[doc.truth.doc_id]
            )
    for doc in docs:
        if doc.truth.doc_id in reprints:
            doc.truth = doc.truth.model_copy(deep=True)
            f = doc.field("po_number")
            assert f is not None
            f.text = f.raw = reprints[doc.truth.doc_id]
            f.bbox_pdf = boxes[doc.original_id]
            if not doc.is_duplicate:
                (filled / "gt" / f"{doc.truth.doc_id}.json").write_text(doc.truth.model_dump_json(indent=2), "utf-8")


def field_label(f: FieldTruth, bbox: scans.Box | None, vendor: Vendor) -> dict[str, Any]:
    """A field's label: the value as printed, normalized, with the printed text and its box."""
    value: Any = f.raw
    if f.key == "po_number":
        value = printed_po(f.text)  # the PO as printed; `expected.po_number` is the one it should match
    elif f.key == "currency":
        value = vendor.currency
    elif f.key in ("total_amount", "subtotal", "tax_amount"):
        value = str(Decimal(str(f.raw)).quantize(Decimal("0.01")))
    return {"value": value, "text": f.text, "page": f.page, "bbox": bbox}


def write_invoice(job: tuple[Doc, str | None, Path, Path, int]) -> dict[str, Any]:
    """Write the agent's input PDF and return its labels record (without `expected` and `seq`)."""
    doc, severity, out, filled, seed = job
    target = out / "invoices" / f"{doc.truth.doc_id}.pdf"
    source = filled / "pdfs" / f"{doc.original_id}.pdf"
    scan = None
    if severity is None:
        shutil.copyfile(source, target)
    else:
        rng = random.Random(f"{seed}:{doc.truth.doc_id}")  # str seeds hash stably, so each doc repeats
        scan = scans.scan(truth=doc.truth, digital_pdf=source, severity=severity, seed=rng.getrandbits(32))
        scan.write_pdf(target)

    fields = {}
    for f in doc.truth.fields:
        if f.key in LABEL_KEYS and f.text:  # an unprinted field (no PO) has no label
            bbox = f.bbox_pdf if scan is None else scan.box_pt(name=f.name, page=f.page)
            fields[f.key] = field_label(f=f, bbox=bbox, vendor=doc.vendor)
    record = {
        "doc_id": doc.truth.doc_id,
        "file": f"invoices/{doc.truth.doc_id}.pdf",
        "vendor_id": doc.vendor.vendor_id,
        "layout": doc.truth.template,
        "split": split_of(doc.vendor_index),
        "kind": doc.kind,
        "degradation": scan.degradation if scan else None,
        "fields": fields,
    }
    if doc.vendor.printed_name:
        record["vendor_name_variant"] = {
            "kind": doc.vendor.name_variant,
            "printed": doc.vendor.printed_name,
            "table": doc.vendor.name,
        }
    return record


def severities(docs: list[Doc], seed: int) -> list[str | None]:
    """Each scanned doc's severity, dealt per vendor; None for a digital PDF."""
    by_vendor: dict[int, list[int]] = {}
    for i, doc in enumerate(docs):
        if not doc.digital:
            by_vendor.setdefault(doc.vendor_index, []).append(i)
    out: list[str | None] = [None] * len(docs)
    for index, positions in by_vendor.items():
        dealt = scans.deal_severities(
            len(positions), docs[positions[0]].held_out_vendor, random.Random(seed * 1000 + index)
        )
        for position, severity in zip(positions, dealt, strict=True):
            out[position] = severity
    return out


def write_invoices(docs: list[Doc], out: Path, filled: Path, seed: int, workers: int) -> list[dict[str, Any]]:
    """Write each PDF (rasterized and degraded if scanned) and return its label."""
    jobs = [(doc, severity, out, filled, seed) for doc, severity in zip(docs, severities(docs, seed), strict=True)]
    if workers <= 1:
        return list(map(write_invoice, jobs))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(write_invoice, jobs, chunksize=4))


def add_expected_and_sequence(records: list[dict[str, Any]], planted: purchasing.Planted) -> None:
    """Each record's expected decision, held-out flag and `seq`: its place among its vendor's invoices
    by date, so memory can learn from earlier invoices only."""
    for record in records:
        expected = planted.expected[record["doc_id"]]
        record["expected"] = vars(expected)
        why = []
        if CASES.get(expected.case) and CASES[expected.case].held_out:
            why.append(expected.case)
        elif record["doc_id"] in planted.reprints:  # a duplicate of a held-out typo
            why.append("reprinted_po")
        if (record["degradation"] or {}).get("severity") == "awful":
            why.append("awful_scan")
        record["held_out"] = bool(why)
        record["held_out_why"] = why
    records.sort(key=lambda r: (r["vendor_id"], r["fields"]["invoice_date"]["value"], r["doc_id"]))
    seq: Counter[str] = Counter()
    for record in records:
        record["seq"] = seq[record["vendor_id"]]
        seq[record["vendor_id"]] += 1


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vendors", type=int, default=5)
    parser.add_argument("--per-vendor", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--digital", type=float, default=0.4, help="fraction of invoices kept as digital PDFs")
    parser.add_argument("--duplicates", type=float, default=0.07, help="fraction of invoices resubmitted")
    parser.add_argument("--distractor-vendors", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    return parser.parse_args()


def main() -> None:
    """Generate one frozen set: PDFs, labels and the purchasing DB."""
    args = parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "invoices").mkdir(parents=True)
    filled = args.out / "filled"

    vendors = make_vendors(n=args.vendors, seed=args.seed)
    distractors = make_distractors(vendors=vendors, n_random=args.distractor_vendors, seed=args.seed)
    lookalikes = {d.lookalike_of: d.vendor_id for d in distractors if d.lookalike_of}
    templates = make_layouts(vendors=vendors, seed=args.seed, out=args.out / "layouts")
    docs = fill_documents(args=args, vendors=vendors, templates=templates, filled=filled)
    docs += pick_duplicates(docs=docs, share=args.duplicates, seed=args.seed)

    planted = purchasing.plant(invoices=[invoice_of(d) for d in docs], lookalikes=lookalikes, seed=args.seed)
    apply_reprints(docs=docs, reprints=planted.reprints, filled=filled)
    purchasing.write_sqlite(path=args.out / "purchasing.sqlite", vendors=vendors + distractors, planted=planted)

    records = write_invoices(docs=docs, out=args.out, filled=filled, seed=args.seed, workers=args.workers)
    add_expected_and_sequence(records=records, planted=planted)
    with (args.out / "labels.jsonl").open("w", encoding="utf-8") as out:
        for record in sorted(records, key=lambda r: r["doc_id"]):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    cases = Counter(e.case for e in planted.expected.values())
    kinds = Counter(r["kind"] for r in records)
    severities = Counter(r["degradation"]["severity"] for r in records if r["degradation"])
    print(f"{len(records)} invoices from {len(vendors)} vendors, {len(planted.purchase_orders)} POs -> {args.out}")
    print("cases:", dict(cases.most_common()))
    print("digital:", kinds["digital"], "scanned:", kinds["scanned"], "severity:", dict(severities))
    print("held out:", sum(r["held_out"] for r in records), "reprinted POs:", len(planted.reprints))
    assert set(planted.reprints) <= {d for d, e in planted.expected.items() if e.case in REPRINTED | {"duplicate"}}


if __name__ == "__main__":
    main()
