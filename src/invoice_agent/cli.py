"""`invoice-agent path/to/invoice.pdf`: one invoice through the workflow, from the command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from invoice_agent.agent import InvoiceWorkflow, memory_checkpointer, new_invoice


def main() -> None:
    """Run one PDF through the workflow; print the decision, or what a reviewer would be asked."""
    parser = argparse.ArgumentParser(description="Match one invoice PDF against the purchase orders.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--db", type=Path, help="purchasing SQLite; default: INVOICE_AGENT_DB, see config.py")
    args = parser.parse_args()

    graph = InvoiceWorkflow.create(args.db).compile(checkpointer=memory_checkpointer())
    doc_id = args.pdf.stem
    out = graph.invoke(new_invoice(doc_id, args.pdf), {"configurable": {"thread_id": doc_id}}, version="v2")
    if out.interrupts:
        print(json.dumps(out.interrupts[0].value, indent=2))
    else:
        print(f"{out.value.decision} against {out.value.po_number} by {out.value.decided_by}")
