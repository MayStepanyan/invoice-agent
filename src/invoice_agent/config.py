"""Where the agent keeps its data; override with environment variables, e.g. in `.env`."""

from __future__ import annotations

import os
from pathlib import Path

from invoice_agent.purchasing.database import PurchasingDB

# The generated buyer's records. Never written: the agent works on a copy.
SEED_DB = Path(os.environ.get("INVOICE_AGENT_SEED_DB", "data/synthetic/purchasing.sqlite"))
DB = Path(os.environ.get("INVOICE_AGENT_DB", "data/agent/purchasing.sqlite"))


def open_db() -> PurchasingDB:
    """The agent's working DB, copied from `SEED_DB` on first use."""
    return PurchasingDB.working_copy(SEED_DB, DB)
