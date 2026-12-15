"""Accounts payable agent: reads vendor invoices, matches them to purchase orders, asks a person when they don't fit.

    uv run --env-file .env invoice-agent path/to/invoice.pdf

Layout: domain (what an invoice is), reading (PDF to Invoice), purchasing (POs and matching rules),
memory (vendor hints), agent (the LangGraph workflow). See docs/architecture.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Run one PDF through the workflow; print the decision, or what a reviewer would be asked."""
    from invoice_agent.agent import InvoiceWorkflow, memory_checkpointer, new_invoice

    parser = argparse.ArgumentParser(description="Match one invoice PDF against the purchase orders.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument(
        "--db",
        type=Path,
        help="purchasing SQLite; default: the working copy of the synthetic set",
    )
    args = parser.parse_args()

    workflow = InvoiceWorkflow.create(args.db) if args.db else InvoiceWorkflow.create()
    graph = workflow.compile(checkpointer=memory_checkpointer())
    doc_id = args.pdf.stem
    out = graph.invoke(
        new_invoice(doc_id, args.pdf),
        {"configurable": {"thread_id": doc_id}},
        version="v2",
    )
    if out.interrupts:
        print(json.dumps(out.interrupts[0].value, indent=2))
    else:
        print(f"{out.value.decision} against {out.value.po_number} by {out.value.decided_by}")
