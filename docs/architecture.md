# Architecture

An invoice PDF goes in; out comes an approval against a purchase order, or a pause for a person
with the reason and the evidence. Code is split by what it knows about:

```
invoice_agent/
├── domain/        what an invoice is: fields, amounts, currencies. No I/O.
├── reading/       PDF → Invoice: words and boxes, the two model calls, validation.
├── purchasing/    the buyer's records: vendors, POs, claims; matching an invoice against them.
├── memory/        per-vendor hints learned from reviewer corrections.
└── agent/         the LangGraph workflow that ties the four together and pauses for review.
```

Dependencies point one way: `agent` → `memory`, `purchasing`, `reading` → `domain`.
`memory` also reads page words from `reading`. Nothing imports `agent` except the evals and the demo.

## One invoice through the workflow

```mermaid
flowchart LR
    extract --> validate --> identify_vendor --> check_duplicate --> match_po --> approve
    validate -. check failed .-> review
    identify_vendor -.-> review
    check_duplicate -.-> review
    match_po -.-> review
    review -- approve --> approve
    review -- reject --> reject
    review -- correct / pick PO --> validate
```

| Step | Does | Fails with |
| --- | --- | --- |
| extract | names the vendor from the page text, loads its hints, makes the read and locate calls | `extraction_failed` |
| validate | parses amounts and currency in code, builds a validated `Invoice` | `extraction_failed` |
| identify_vendor | exact name, else fuzzy match with a clear winner | `unknown_vendor` |
| check_duplicate | same vendor and invoice number seen before | `duplicate_invoice` |
| match_po | printed PO, else a re-read of the scan, else a one-digit-off PO that agrees on currency and amount; claims it; compares currency and amount; checks confidence | `no_po_on_invoice`, `no_open_po`, `po_not_open`, `po_belongs_to_other_vendor_or_invoice`, `currency_mismatch`, `amount_out_of_tolerance`, `low_confidence` |
| review | LangGraph interrupt; the answer approves, rejects, or corrects a field and re-runs the checks | — |

## Main types

| Package | Type | Role |
| --- | --- | --- |
| domain | `Invoice`, `LocatedField[T]` | validated fields, each with its printed text, page box and confidence |
| reading | `Document`, `Page`, `Word` | a PDF as words with boxes, from the text layer or OCR |
| reading | `FieldReader` / `ClaudeFieldReader` | the two model calls: read values, then cite the words they were printed in |
| reading | `InvoiceReader` | document → `Extraction` → `Invoice` (or the reasons it is not one) |
| purchasing | `PurchasingDB` | SQLite: vendors, POs, the agent's claims, decisions and corrections |
| purchasing | `POMatcher` | the matching rules: which PO, does it fit, which candidates to show |
| purchasing | `VendorMatcher` | printed vendor name → vendor table row |
| memory | `VendorMemory` | hints per vendor in a LangGraph store, promoted after repeated corrections |
| agent | `InvoiceWorkflow` | the graph's nodes as methods over the services above |
| agent | `InvoiceState`, `ReviewRequest`, `ReviewAnswer` | typed graph state and the review contract |

## Conventions

- Typed everywhere; pydantic models for data that crosses a boundary (graph state, DB rows, model output).
- Names say what a thing is in accounts-payable terms (`PurchaseOrder`, `ReviewReason`), not how it is built.
- Leading underscore for helpers a module does not export.
- Docstrings and comments give the reason a reader could not guess, once.
- Money is `Decimal`, parsed by code, never by the model.
