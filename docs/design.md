# Accounts payable agent design

Dec 12, 2026 · @Mayis

## Goal and scope

The agent checks incoming vendor invoices against open purchase orders and only asks a human when something does not match. It is a portfolio project for learning LangGraph, LangSmith, evals and vector search on a realistic accounts payable workflow, built on existing Document AI experience.

**In scope for v1**

- Inputs: English-language digital PDFs and scanned PDFs
- Fields: PO number, invoice number, vendor name, currency, total amount
- Two-way match: invoice against purchase order, plus a duplicate-invoice check
- Data: self-generated invoices, POs and a vendor table (see Evaluation)

**Out of scope for v1**

- Line items, goods receipts (three-way match), email ingestion, payments
- Partial or multiple invoices per PO: v1 assumes one invoice per PO
- Image files (PNG, JPEG) and non-English invoices
- Free-form chat during review, and a custom review UI
- Real estate documents, to stay clear of client work

## Ingestion and normalization

Every input is normalized to one common format: page images, plus a text layer when the file has one. New sources such as email attachments only need a converter in front of this layer.

- **Digital PDFs**: keep the native text layer and its word boxes, which are free and exact.
- **Scanned PDFs**: run OCR (Tesseract) on the page images to get words, boxes and per-word confidence.
- **Telling them apart**: characters per page, plus a sanity check that the text is not garbage. A PDF with a bad OCR layer from an earlier scan is treated as a scan.

## Extraction schema and validation

Extracted fields are validated with a Pydantic model before any matching happens.

| Field | Type | Validation rule |
| --- | --- | --- |
| PO number | string | Required for direct matching; missing triggers candidate search |
| Invoice number | string | Required, non-empty |
| Vendor name | string | Required; normalized for lookup |
| Currency | ISO 4217 code | Required; must equal the PO currency |
| Total amount | decimal | Greater than zero |

- **Amounts are parsed by code, not the LLM**: handle "1.234,56" vs "1,234.56" and map currency symbols to ISO codes before building a Decimal.
- **Two calls, read then locate**: the read call gets the page images and returns the values as printed, with no locations. The locate call gets the page images, every word numbered (`[12]1,440.00`) and the read values, and returns the word numbers of each value. Code turns those into boxes and checks the cited words say the read value. Separate calls because one call doing both does each worse, and the split gives that check.
- **Fallback search**: a value the locate call does not cite is searched for in code; when it appears twice (a total that also matches the subtotal), the copy nearest its label keyword wins.
- **Confidence**: from checks code runs, never the model's own rating: OCR confidence of the words, whether the cited words match the read value, cited vs found by search, and whether the value parsed. Text-layer words count as 1.0. A value not found on the page gets low confidence and goes to review.
- **Vendor identification**: header text or tax ID, fuzzy matched against the vendor table, happens before extraction so the vendor profile can be loaded.

## Matching against purchase orders

Open purchase orders sit in a SQLite database with vendor, amount, currency and an unpaid flag; each invoice is matched against them. A duplicate check on vendor plus invoice number runs first.

```mermaid
flowchart LR
    po{PO number matches an open PO?}
    po -- yes --> compare[compare currency and amount]
    po -- no --> reocr[re-OCR the PO region, fuzzy match]
    reocr -- one PO, vendor and amount agree --> compare
    reocr -- nothing --> candidates[SQL search: vendor's open POs within tolerance]
    candidates --> review[reviewer picks]
```

- **PO typos**: a printed number up to two edits from an open PO (letters that look like digits read as digits) counts only if that PO is the one whose currency and amount also agree.
- **Tolerance**: an amount passes if it is within both 1% and 5.00, whichever is stricter. The limits live in the purchasing database's `config` table, so the agent and the eval labels use the same values. A currency mismatch is a hard fail, never "out of tolerance".
- **Unreadable or wrong PO number**: on scans, re-OCR the cropped region with changed settings (upscaled crop, single-line mode `--psm 7`, a character whitelist for PO numbers), then fuzzy match. Digital PDFs skip re-OCR.
- **Corroboration**: a fuzzy match counts only if vendor and amount also agree, so a typo cannot land on a neighbouring PO.
- **Nothing found**: a filtered SQL query finds the vendor's open POs within the amount tolerance; the top candidates go to the reviewer.
- **One invoice per PO**: a matched PO is locked, so two invoices arriving together cannot both be approved.
- **Vendor names** ("ACME Inc." vs "Acme Incorporated") match with rapidfuzz. Milvus over character trigrams was benchmarked against it and lost: fewer right, some wrong, 100× slower (`evals.vendors`). It stays in the benchmark only.

## Human in the loop

The graph pauses with a LangGraph interrupt whenever a check fails, and resumes once the reviewer decides.

- **What the reviewer sees**: extracted fields, the page region each came from, the matched or candidate POs, and why the agent stopped.
- **What the reviewer can do in v1**: approve, pick a candidate PO, correct a field, or reject. Free-form chat comes after v1.
- **Review screen**: LangGraph Studio or Agent Inbox; no custom UI in v1.
- Every correction is logged with the field, old value, new value and reviewer, which feeds memory and evals.

## Memory design

Memory has two layers: short-term state per invoice and long-term vendor profiles that make extraction better over time.

| Layer | Lifetime | Holds | LangGraph mechanism |
| --- | --- | --- | --- |
| Short-term | One invoice | Conversation, extracted fields, corrections, decisions | Checkpointer, per thread |
| Long-term | Across invoices | Vendor profiles: layout hints, where fields sit, recurring quirks | Store, keyed by vendor |

**Guardrails against learning garbage**

- Promote a hint to a vendor profile only after it repeats, for example three or four consistent corrections.
- Store each hint with a confidence score and its source (who corrected it, when), so bad hints are traceable and removable.
- Validate hints against outcomes: if a hint makes later extractions worse on the eval set, demote or drop it.
- Treat memory as hints, never rules: validation and matching still run, so a bad hint can slow things down but cannot approve a wrong payment.

## Evaluation and observability

The eval set is what makes this project stand out, so it is built early, not at the end.

- **Generator**: `synthetic/` uses [formfill](https://github.com/MayStepanyan/formfill) to render invoices from HTML layouts with Faker values, with exact ground truth for every field: value, printed text and box.
- **One vendor, one layout**: each vendor keeps its layout, invoice number format, PO wording and PO position (header table, its own line, or footer only) across all its invoices, as real vendors do. Some print their own order number next to the PO as a decoy. This is what vendor memory learns.
- **Digital and scanned**: about 40% stay digital PDFs; the rest become image-only scanned PDFs, most with rotation, blur, noise and JPEG artefacts.
- **Purchasing database**: the POs and the vendor table come from the same ground truth. Every invoice bills one fictional buyer, and subtotal plus tax equals the total to the cent.
- **Planted cases**: clean match, amount within tolerance, PO typo, amount over tolerance, wrong currency, PO already paid, no PO in the database, no PO printed, and duplicates re-scanned with different noise. Each invoice's label states the expected decision, the reason and the PO it should match. Decoy POs with nearby amounts and look-alike vendor names make candidate search and vendor matching non-trivial.
- **Splits**: train, dev and test split by vendor, so dev and test layouts are never seen in training. Within a vendor, invoices are ordered by date, so memory learns only from earlier ones.
- **Sizes**: a demo set of 5 vendors × 6 invoices by default; an eval set of about 50 × 20.
- **Frozen versions**: each dataset version is generated once and stored outside git; the agent and the evals read only the frozen copy. Regenerating does not reproduce a version yet: formfill seeds values from the layout PDF's bytes, and Chrome writes a new creation date into every layout.
- [FATURA](https://arxiv.org/abs/2311.11856) is an optional extra test of extraction on unseen layouts: its 50 layouts each have one seller, which suits vendor memory, but it has no PO numbers and its totals do not add up.

| What is measured | Metric | Target |
| --- | --- | --- |
| Matching safety | Wrong auto-approvals (false positives, auto-approve = positive class) | 0 on the eval set |
| Review cost | Escalation rate | Under about 20% |
| Extraction | Field accuracy after normalization, digital vs scanned; amounts exact to the cent | To be set after the first run |
| Human review | Share of escalations that caught a real error | Reported |
| Memory | Extraction accuracy with vs without vendor hints | Reported |
| Cost and speed | Cost and latency per invoice; own pipeline vs a plain LLM call | Reported |

- A correct escalation of a bad invoice counts as a true negative.
- A simulated reviewer answers from the ground truth, so memory promotion and the memory on vs off comparison have corrections to work with.
- No leakage: within each vendor, earlier invoices can teach memory and only later invoices are scored.
- LangSmith traces every run, so a failure can be followed node by node.
- Prompts are versioned; each change runs the eval set before release, and a regression rolls back to the previous version.
- The README ends with an honest error analysis: where it fails and why.

## Stack and roadmap

| Concern | Tool |
| --- | --- |
| Language | Python 3.14 |
| Orchestration, interrupts, memory | LangGraph |
| Tracing and eval runs | LangSmith |
| Review screen | LangGraph Studio or Agent Inbox |
| Validation | Pydantic |
| POs, vendors, duplicate check | SQLite |
| Fuzzy vendor names | rapidfuzz (Milvus benchmarked, not used) |
| Text and OCR | PyMuPDF for digital PDFs, Tesseract for scans |
| Data generation | formfill (HTML layouts in Chrome, Faker), pinned as the `synthetic` dependency group |
| Serving | FastAPI |

At about 20 hours a week plus weekends:

1. Invoice generator with POs, vendor table, planted mismatches and noisy scan renders (done: `synthetic/`).
2. Ingestion, extraction, amount parsing and Pydantic validation; first extraction eval numbers.
3. Graph with duplicate check, direct matching, tolerances, PO locking and the review interrupt; LangSmith tracing.
4. Fuzzy PO matching with the re-OCR retry, SQL candidate search, and vendor-name matching in Milvus vs rapidfuzz.
5. Long-term vendor memory with its guardrails; simulated reviewer; memory on vs off.
6. Prompt versioning, rollback, cost and latency report, README with error analysis.

Line items and three-way matching come after v1.
