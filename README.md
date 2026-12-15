# invoice-agent

An accounts payable agent. It reads a vendor invoice (digital or scanned PDF), matches it against the
buyer's open purchase orders, and approves it. When something doesn't fit it stops and asks a person,
with the reason and the evidence.

The rule it is built around: **never approve a wrong invoice**. Asking a person costs a minute;
paying the wrong amount costs money. So every check that can fail sends the invoice to review.

Portfolio project for LangGraph, LangSmith and evals. All data is synthetic.

## What it does with one invoice

```mermaid
flowchart LR
    extract --> validate --> identify_vendor --> check_duplicate --> match_po --> approve
    validate -. failed .-> review
    identify_vendor -.-> review
    check_duplicate -.-> review
    match_po -.-> review
    review -- approve --> approve
    review -- reject --> reject
    review -- correct a field / pick a PO --> validate
```

1. **extract**: two Claude calls. The first reads five fields as printed (PO number, invoice
   number, vendor, currency, total). The second points at the words on the page each value came
   from, so code can check the read value is really printed there and draw its box.
2. **validate**: code, not the model, parses `1.234,56` vs `1,234.56` and `€` vs `EUR`, then builds
   a validated `Invoice`. Each field gets a confidence from checks code ran (OCR confidence, does
   the cited text match, was it found by search), never from the model's own opinion.
3. **identify_vendor**: exact name, else a fuzzy match that must be both close and clearly ahead
   of the runner-up. "Acme Ltd" vs "Acme Group Ltd" too close to call → a person picks.
4. **check_duplicate**: same vendor and invoice number seen before → review.
5. **match_po**: find the PO, claim it so no second invoice can use it, then compare currency
   (must be equal) and amount (within 1% and 5.00, whichever is stricter). If the printed PO number
   matches nothing: re-OCR its box on scans, then accept a PO up to two typos away (letters read as
   the digits they look like) only if it is the one open PO whose currency and amount also agree.
   Still nothing → show the reviewer the closest open POs.
6. **review**: a LangGraph interrupt. The reviewer approves, rejects, corrects a field, or picks a
   PO; a correction re-runs the checks.

Corrections also teach **vendor memory** (kept in the LangGraph store: persistent under
`langgraph dev`, per-run in the CLI and demo): "on this vendor's invoices the PO is the number next to
*PO Number*, not the one next to *Job no.*". A hint is only used after 3 consistent corrections and
is dropped when later corrections disagree. Hints go into the read prompt; they never skip a check.

## Why a fixed workflow, not a free-running agent

The model reads; code decides. Claude copies five fields off the page and says where it saw them.
Whether to pay is a fixed sequence of checks in code, each with a named reason to stop. No model
output can approve an invoice, so a hallucination costs at most a review, never a payment. Every
decision can be replayed and explained from the state and the purchasing DB.

What makes it more than a script: it pauses mid-run for a person and resumes where it stopped
(LangGraph interrupt + checkpoint), it takes corrections and re-runs the checks, and it learns
per-vendor reading hints from those corrections.

## Results

Eval set: 1,070 synthetic invoices from 50 vendors, 64% scanned (graded clean / mild / bad /
awful), split by vendor into train / dev / test. Labels come from a separate business-rules
script (`synthetic/policy.py`), not from the agent's code. Test holds cases train and dev never
show: new PO typo kinds, a decoy PO with no real one, awful scans.

Matching, with fields taken from the labels (no model calls):

| | dev | test |
| --- | --- | --- |
| Wrong auto-approvals | **0** | **0** |
| Decisions correct, first run | 98.6% | 82.2% (held-out cases: 54.5%) |
| Decisions correct, after the fix below | 100% | 100% |

The first test run caught a real gap: the PO typo match only allowed one changed digit, so
dropped, added or doubly-changed digits and letters printed for digits (`PO-5070BB`) went to
review. All 57 misses were safe escalations; none was a wrong approval. The fix (up to two edits,
look-alike letters mapped to digits, still exactly one PO must fit the amount) brings both splits to
100%, but test has now shaped the code, so that number is no longer blind.

Reading, with real extraction (Claude Haiku 5.5, 2 calls per invoice) on a random 54-invoice sample
of test, capped at $0.05:

| | digital (16) | scanned (38) |
| --- | --- | --- |
| Fields read right | 99% (1 miss) | 100% |
| Fields found on the page | 99% | 86% |
| Cost per invoice / p50 / p95 | $0.0009 / 4.6 s / 11.3 s | |

The model reads the right value even off awful scans, from the page image. What degrades is
verification: on bad and awful scans OCR garbles the words, so code can't confirm the value is
printed where the model says. A field it can't confirm scores below the confidence bar, and the
invoice goes to review. 12 of 54 invoices had a field not found in its labelled place, including
all 6 awful scans. That is the design working (unverified means a person looks), and it is the
agent's main cost on bad scans: a reviewer's minute even when the read was right. Better OCR on the
cited region would win most of those back.

The one miss: a bare `619414` under an "Order No." header, read as "no PO". That invoice goes to
review either way: its number matches no real PO.

Other findings:

- **Pipeline vs one plain LLM call** (PDF in, fields out): same accuracy on dev; the plain call is 3×
  cheaper and 2.7× faster. What the pipeline buys is boxes, validation and confidence, which is what
  makes "ask a person" possible. Not accuracy on easy invoices.
- **Vendor names, rapidfuzz vs Milvus** (1,083 printed-name variants and unknown names, 150
  vendors): rapidfuzz 921 right, 0 wrong, 0.02 ms; Milvus at best 726 right, 5 wrong (look-alikes
  like "X Group" for "X"), 3.3 ms. The agent uses rapidfuzz; Milvus lives only in the benchmark.
  Character trigrams, not an embedding model: vendor names are spelling, not meaning.
- **Vendor memory** (scripted reader that makes one layout-specific mistake per vendor): first-read
  field accuracy 80% → 91%, reviewer corrections 17 → 8, wrong approvals 0 → 0.

## Run it

Python 3.14, [uv](https://docs.astral.sh/uv/), Tesseract (`apt install tesseract-ocr`).

```sh
uv sync
cp .env.example .env    # ANTHROPIC_API_KEY; LangSmith keys if you want traces
```

```sh
# one invoice through the graph
uv run --env-file .env invoice-agent data/synthetic/invoices/003_masthead_0001.pdf

# demo UI: extract, match & review, eval runs
uv run --group demo --env-file .env python -m demo.app

# LangGraph Studio
uv run --env-file .env langgraph dev
```

Evals (`--source labels` uses ground-truth fields: no API calls):

```sh
uv run python -m evals.matching --data data/synthetic_eval_v2 --split test  # decisions: wrong approvals, escalation
uv run --env-file .env python -m evals.matching --source extract  # same, with real extraction
uv run --env-file .env python -m evals.extraction --split dev     # field accuracy, cost, latency per run
uv run python -m evals.runs <released>.jsonl <candidate>.jsonl    # $/invoice, p50/p95; exit 1 on a regression
uv run python -m evals.vendors                                    # rapidfuzz vs Milvus
uv run python -m evals.memory                                     # vendor memory on vs off
```

Generating data needs [formfill](https://github.com/MayStepanyan/formfill) and Chrome:

```sh
uv run --group synthetic python -m synthetic.generate                                  # 5 vendors × 6
uv run --group synthetic python -m synthetic.generate --vendors 50 --per-vendor 20 --workers 3 --out data/synthetic_eval_v2
```

`data/` is not in git. Each generated set is frozen; the agent writes to its own working copy
(`data/agent/`).

## Code

```
src/invoice_agent/
├── domain/       Invoice, LocatedField, money parsing. No I/O.
├── reading/      PDF → Invoice: Document (words + boxes), ClaudeFieldReader, InvoiceReader, prompts/
├── purchasing/   PurchasingDB (SQLite), POMatcher (the matching rules), VendorMatcher
├── memory/       VendorMemory: hints per vendor in a LangGraph store
└── agent/        InvoiceWorkflow (graph nodes), InvoiceState, ReviewRequest / ReviewAnswer
evals/            one script per question, each writes a run file to data/runs/
synthetic/        invoice generator, labels and the PO database
demo/             Gradio app
```

The reasoning behind the design, and the plan it was built to, is in [docs/design.md](docs/design.md).

A few choices worth knowing:

- **Amounts are parsed by code.** The model copies text; `Decimal` does the math.
- **Read, then locate, in two calls.** One call doing both does each worse, and the split lets code
  check that the cited words say the read value.
- **The PO claim is taken at match time**, not at approval, so an invoice waiting in review still
  holds its PO against a second invoice.
- **Prompts are versioned** (`reading/prompts/v1.toml`, `v2.toml`). A new version ships only if
  `evals.runs` shows no field getting worse on dev; rollback is one constant.
- **Graph state is typed** (`InvoiceState`, pydantic) and survives a checkpoint: with a persistent
  checkpointer (Studio has one) a review can be answered after a restart.

## Limits

- Five fields, one invoice per PO, English, PDFs only. No line items, no three-way match.
- Synthetic data only. Labels and agent follow the same written rules, so matching from labels
  scores what the rules allow; real extraction on the hard set is still to run.
- Vendor memory has only been shown on a scripted reader: on real extraction Claude already read
  every dev field right, so there was nothing to learn.
- Tolerance is global, not per vendor.
