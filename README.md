# invoice-agent

Accounts-payable agent. Reads a vendor invoice PDF, matches it to a purchase order, approves it.
Anything off goes to a person with the reason. It never approves a wrong invoice: a review costs a
minute, a wrong payment costs money.

LangGraph + Claude. Synthetic data.

## Flow

```mermaid
flowchart LR
    extract --> validate --> vendor["identify vendor"] --> dup["check duplicate"] --> match["match PO"] --> approve
    validate -.-> review
    vendor -.-> review
    dup -.-> review
    match -.-> review
    approve -.->|"PO used meanwhile"| review
    review -->|approve| approve
    review -->|reject| reject
    review -->|"correct / pick PO"| validate
```

- **extract**: Claude reads five fields (PO, invoice no., vendor, currency, total), then cites the
  words each came from.
- **validate**: code parses amounts and currencies; confidence comes from checks, not the model.
- **identify vendor**: exact name, else a fuzzy match that is clearly ahead of the runner-up.
- **check duplicate**: same vendor + invoice number seen before, unless rejected → review.
- **match PO**: same currency, amount within 1% of the total, capped at 5.00. A printed PO number
  up to two typos off counts only if it is the one open PO whose amount fits. A PO a reviewer types
  is taken as typed. Approval uses the PO up; nothing is held while an invoice waits in review.
- **review**: LangGraph interrupt. Approve, reject, correct a field or pick a PO.

Corrections feed **vendor memory**: after 3 consistent ones, a reading hint for that vendor goes
into the prompt. Hints never skip a check.

The model only reads. Code decides, so a hallucination costs a review, never a payment.

## Results

1,070 invoices, 50 vendors, 64% scanned, split by vendor. Labels come from a separate rules script.

| Matching (fields from labels) | dev | test |
| --- | --- | --- |
| Wrong approvals | 0 | 0 |
| Correct, first run | 98.6% | 82.2% |
| Correct, after the PO typo fix | 100% | 100% (no longer blind) |

Reading, Claude Haiku 5.5 on 54 random test invoices ($0.05):

| | digital | scanned |
| --- | --- | --- |
| Fields read right | 99% | 100% |
| Fields found on the page | 99% | 86% |

$0.0009 per invoice, p50 4.6 s. Bad scans don't break reading; they break verification, so those
invoices go to review.

- One plain call (PDF in, fields out) is as accurate and 3× cheaper. The pipeline buys boxes and
  confidence, which is what makes review possible.
- Vendor names: rapidfuzz 921 right / 0 wrong at 0.02 ms vs Milvus 726 / 5 at 3.3 ms.
- Vendor memory: first-read accuracy 80% → 91%, corrections 17 → 8.

## Run

Python 3.14, [uv](https://docs.astral.sh/uv/), `tesseract-ocr`.

```sh
uv sync
cp .env.example .env   # ANTHROPIC_API_KEY; LangSmith keys for traces

uv run --env-file .env invoice-agent data/synthetic/invoices/003_masthead_0001.pdf
uv run --group demo --env-file .env python -m demo.app   # UI
uv run --env-file .env langgraph dev                     # Studio
```

Evals:

```sh
uv run python -m evals.matching --data data/synthetic_eval_v2 --split test   # no API calls
uv run --env-file .env python -m evals.extraction --split dev --budget 0.05
uv run python -m evals.runs <baseline>.jsonl <candidate>.jsonl              # exit 1 on regression
uv run python -m evals.vendors
uv run python -m evals.memory
```

Data generation needs [formfill](https://github.com/MayStepanyan/formfill) (private) and Chrome:

```sh
uv run --group synthetic python -m synthetic.generate --vendors 50 --per-vendor 20 --workers 3 --out data/synthetic_eval_v2
```

## Code

```
src/invoice_agent/
├── domain/      Invoice, money parsing
├── reading/     PDF → fields: OCR, Claude calls, prompts
├── purchasing/  SQLite DB, PO and vendor matching
├── memory/      vendor hints
└── agent/       the graph
evals/           one script per question
synthetic/       data generator
demo/            Gradio app
```

Design notes: [docs/design.md](docs/design.md).

## Limits

- Five fields, one invoice per PO, PDFs only. No line items.
- Synthetic data; labels and agent follow the same written rules.
- Vendor memory is shown on a scripted reader only.
