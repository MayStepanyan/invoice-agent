"""Module-level graph for `langgraph dev`, which brings its own checkpointer and store."""

from invoice_agent.agent.workflow import InvoiceWorkflow

graph = InvoiceWorkflow.create().compile()
