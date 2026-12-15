"""Generate the synthetic invoice set: scanned PDFs, field labels, expected decisions and the purchasing database.

    uv run --group synthetic python -m synthetic.generate                                   # demo: 5 vendors x 6 invoices
    uv run --group synthetic python -m synthetic.generate --vendors 50 --per-vendor 20     # eval-sized

formfill's layout step drives the installed Google Chrome.

Writes to --out (default data/synthetic):
    layouts/        one formfill layout per vendor
    filled/         formfill output: digital PDFs, page images, ground truth (+ debug overlays)
    invoices/       {doc_id}.pdf, the agent's input: digital PDFs (text layer) and image-only scans
    labels.jsonl    per invoice: fields with value, printed text and box, expected decision, split
    purchasing.sqlite  vendors, purchase orders, tolerance config
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from formfill import Chrome, DocumentTruth, FieldTruth, Filler, Pack, Template

from synthetic import purchasing, scans
from synthetic.purchasing import Invoice, canonical_po
from synthetic.vendors import Vendor, make_distractors, make_vendors

PACK = Path(__file__).parent / "pack"
LABEL_KEYS = [
    "po_number", "invoice_number", "vendor_name", "currency", "total_amount",
    "subtotal", "tax_amount", "invoice_date", "vendor_tax_id", "vendor_order_ref",
]


@dataclass
class Doc:
    """One generated invoice before it is written out."""

    truth: DocumentTruth
    scan: scans.Scan | None  # None for a digital PDF
    vendor_index: int
    vendor: Vendor

    @property
    def kind(self) -> str:
        return "digital" if self.scan is None else "scanned"

    @property
    def original_id(self) -> str:
        return self.truth.doc_id.removesuffix("_dup")

    @property
    def is_duplicate(self) -> bool:
        return self.original_id != self.truth.doc_id


def split_of(vendor_index: int) -> str:
    """Split by vendor, so dev and test layouts are never seen in train."""
    return {3: "dev", 4: "test"}.get(vendor_index % 5, "train")


def make_layouts(vendors: list[Vendor], seed: int, out: Path) -> list[Path]:
    """One formfill layout per vendor, pinned to its name and locale."""
    pack = Pack.load(PACK)
    pack.data["vendors"] = [v.as_dict() for v in vendors]
    with Chrome() as chrome:
        for i, vendor in enumerate(vendors):
            only = {"vendor": [i], "locale": [vendor.locale]}
            (result,) = pack.make(1, seed=seed * 100_003 + i, out=out, chrome=chrome, only=only)
            if result.record["overlaps"]:
                print(f"warning: {vendor.vendor_id} layout overlaps: {result.record['overlaps']}")
    return Template.find([out])


def fill_documents(args: argparse.Namespace, vendors: list[Vendor], templates: list[Path], filled: Path) -> list[Doc]:
    """Fill every layout `--per-vendor` times; keep `--digital` of them as digital PDFs, scan the rest."""
    by_layout = {f"{i:03d}": (i, v) for i, v in enumerate(vendors)}
    filler = Filler(filled, augment=args.augment, debug=args.debug)
    pick = random.Random(args.seed)
    docs, mismatches = [], 0
    for document in filler.fill_many(templates, n=args.per_vendor, seed=args.seed, workers=args.workers):
        truth = document.truth
        mismatches += bool(document.readback_mismatches)
        index, vendor = by_layout[truth.template[:3]]
        digital = pick.random() < args.digital
        scan = None if digital else scans.from_filled(truth=truth, filled_dir=filled)
        docs.append(Doc(truth=truth, scan=scan, vendor_index=index, vendor=vendor))
    if mismatches:
        print(f"warning: {mismatches} documents have read-back mismatches; see {filled / 'manifest.jsonl'}")
    return docs


def add_duplicates(docs: list[Doc], share: float, filled: Path, seed: int) -> list[Doc]:
    """Rescans of a random `share` of the documents, as invoices a vendor sent twice."""
    rng = random.Random(seed)
    duplicates = []
    for doc in rng.sample(docs, round(len(docs) * share)):
        scan = scans.rescan(
            truth=doc.truth, digital_pdf=filled / "pdfs" / f"{doc.truth.doc_id}.pdf", seed=rng.getrandbits(32)
        )
        truth = doc.truth.model_copy(update={"doc_id": f"{doc.truth.doc_id}_dup"})
        duplicates.append(Doc(truth=truth, scan=scan, vendor_index=doc.vendor_index, vendor=doc.vendor))
    return duplicates


def field_label(f: FieldTruth, bbox: scans.Box | None, vendor: Vendor) -> dict[str, Any]:
    """A field's label: the value the agent should end up with, the printed text and its box."""
    value: Any = f.raw
    if f.key == "po_number":
        value = canonical_po(f.text)
    elif f.key == "currency":
        value = vendor.currency
    elif f.key in ("total_amount", "subtotal", "tax_amount"):
        value = str(Decimal(str(f.raw)).quantize(Decimal("0.01")))
    return {"value": value, "text": f.text, "page": f.page, "bbox": bbox}


def write_invoice(doc: Doc, out: Path, filled: Path) -> tuple[Invoice, dict[str, Any]]:
    """Write the agent's input PDF; return the invoice for the PO database and its labels record."""
    target = out / "invoices" / f"{doc.truth.doc_id}.pdf"
    if doc.scan is None:
        shutil.copyfile(filled / "pdfs" / target.name, target)
    else:
        doc.scan.write_pdf(target)

    fields = {}
    for f in doc.truth.fields:
        if f.key in LABEL_KEYS:
            bbox = f.bbox_pdf if doc.scan is None else doc.scan.box_pt(name=f.name, page=f.page)
            fields[f.key] = field_label(f=f, bbox=bbox, vendor=doc.vendor)

    invoice = Invoice(
        doc_id=doc.truth.doc_id,
        vendor=doc.vendor,
        po_number=fields["po_number"]["value"],
        total=Decimal(fields["total_amount"]["value"]),
        issued_on=date.fromisoformat(fields["invoice_date"]["value"]),
        duplicate_of=doc.original_id if doc.is_duplicate else None,
    )
    record = {
        "doc_id": doc.truth.doc_id,
        "file": f"invoices/{doc.truth.doc_id}.pdf",
        "vendor_id": doc.vendor.vendor_id,
        "layout": doc.truth.template,
        "split": split_of(doc.vendor_index),
        "kind": doc.kind,
        "augmented": doc.scan is not None and (doc.truth.augmented or doc.is_duplicate),
        "fields": fields,
    }
    return invoice, record


def add_expected_and_sequence(records: list[dict[str, Any]], planted: purchasing.Planted) -> None:
    """Each record's expected decision, and `seq`: its place among its vendor's invoices by date,
    so memory can learn from earlier invoices only."""
    by_vendor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        record["expected"] = vars(planted.expected[record["doc_id"]])
        by_vendor[record["vendor_id"]].append(record)
    for vendor_records in by_vendor.values():
        vendor_records.sort(key=lambda r: (r["fields"]["invoice_date"]["value"], r["doc_id"]))
        for seq, record in enumerate(vendor_records):
            record["seq"] = seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vendors", type=int, default=5)
    parser.add_argument("--per-vendor", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--digital", type=float, default=0.4, help="fraction of invoices kept as digital PDFs")
    parser.add_argument("--augment", type=float, default=0.7, help="fraction of scans that get photo noise")
    parser.add_argument("--duplicates", type=float, default=0.07, help="fraction of invoices resubmitted")
    parser.add_argument("--distractor-vendors", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--debug", action="store_true", help="also write box overlays")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "invoices").mkdir(parents=True)
    filled = args.out / "filled"

    vendors = make_vendors(n=args.vendors, seed=args.seed)
    templates = make_layouts(vendors=vendors, seed=args.seed, out=args.out / "layouts")
    docs = fill_documents(args=args, vendors=vendors, templates=templates, filled=filled)
    docs += add_duplicates(docs=docs, share=args.duplicates, filled=filled, seed=args.seed)

    written = [write_invoice(doc=doc, out=args.out, filled=filled) for doc in docs]
    invoices = [invoice for invoice, _ in written]
    records = [record for _, record in written]

    # Originals before duplicates: a duplicate's expected PO comes from its original.
    planted = purchasing.plant(invoices=sorted(invoices, key=lambda i: i.duplicate_of is not None), seed=args.seed)
    distractors = make_distractors(vendors=vendors, n_random=args.distractor_vendors, seed=args.seed)
    purchasing.write_sqlite(path=args.out / "purchasing.sqlite", vendors=vendors + distractors, planted=planted)

    add_expected_and_sequence(records=records, planted=planted)
    with (args.out / "labels.jsonl").open("w", encoding="utf-8") as out:
        for record in sorted(records, key=lambda r: r["doc_id"]):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    cases = Counter(e.case for e in planted.expected.values())
    kinds = Counter(r["kind"] for r in records)
    print(f"{len(records)} invoices from {len(vendors)} vendors, {len(planted.purchase_orders)} POs -> {args.out}")
    print("cases:", dict(cases.most_common()))
    print("digital:", kinds["digital"], "scanned:", kinds["scanned"])


if __name__ == "__main__":
    main()
