"""Rows of the buyer's purchasing data, and the amount tolerance from its config."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal

from pydantic import BaseModel

from invoice_agent.domain.money import CENT


class Vendor(BaseModel):
    """A row of the vendor table."""

    vendor_id: str
    name: str
    currency: str


class PurchaseOrder(BaseModel):
    """A PO as issued by the buyer; only status "open" may be invoiced against."""

    po_number: str
    vendor_id: str
    amount: Decimal
    currency: str
    status: str


class Tolerance(BaseModel):
    """How far an invoice total may be from its PO amount: a share of the total and a cap."""

    pct: Decimal
    abs: Decimal

    def limit(self, total: Decimal) -> Decimal:
        """Both limits apply, so the stricter wins; rounded down so the edge case never passes by a cent."""
        return min((total * self.pct).quantize(CENT, ROUND_DOWN), self.abs)
