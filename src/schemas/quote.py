"""Supplier Comparison Quote schema.

A single PDF quote parses to ``SupplierQuote``. ``compare_quotes`` lines up several
parsed quotes item-by-item so a buyer (or agent) can pick the cheapest compliant offer.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import Field, computed_field

from src.schemas.common import Num, Party, StrictModel, amounts_agree, sum_or_none, totals_agree

SCHEMA_NAME = "quote"
SCHEMA_VERSION = "1.0.0"
DESCRIPTION = (
    "Supplier quotation / price offer: supplier, validity, payment & delivery terms, "
    "line items with qty, unit price, amount and lead time; comparable across suppliers."
)


class QuoteLineItem(StrictModel):
    item_code: str | None = None
    description: str = Field(..., min_length=1)
    brand_model: str | None = Field(None, description="Manufacturer / model offered")
    unit: str | None = None
    qty: Num | None = None
    unit_price: Num | None = None
    amount: Num | None = None
    lead_time_days: int | None = Field(None, ge=0)
    page: int | None = Field(None, ge=1)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def arithmetic_ok(self) -> bool | None:
        return amounts_agree(self.qty, self.unit_price, self.amount)


class SupplierQuote(StrictModel):
    supplier: Party = Field(default_factory=Party)
    quote_number: str | None = None
    quote_date: date | None = None
    valid_until: date | None = None
    currency: str | None = None
    payment_terms: str | None = None
    delivery_terms: str | None = None
    items: list[QuoteLineItem] = Field(default_factory=list)
    subtotal: Num | None = None
    tax: Num | None = None
    total: Num | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def computed_subtotal(self) -> Num | None:
        return sum_or_none([i.amount for i in self.items])

    @computed_field  # type: ignore[prop-decorator]
    @property
    def totals_reconcile(self) -> bool | None:
        return totals_agree(self.subtotal, self.computed_subtotal) or totals_agree(
            self.total, self.computed_subtotal
        )


class ComparedOffer(StrictModel):
    supplier: str
    unit_price: Num | None = None
    amount: Num | None = None
    lead_time_days: int | None = None


class ComparisonRow(StrictModel):
    key: str
    description: str
    offers: list[ComparedOffer]
    best_supplier: str | None = None


class QuoteComparison(StrictModel):
    currency_mismatch: bool
    rows: list[ComparisonRow]
    supplier_totals: dict[str, Num | None]
    cheapest_supplier: str | None = None


def _item_key(item: QuoteLineItem) -> str:
    if item.item_code:
        return item.item_code.strip().upper()
    return re.sub(r"[^a-z0-9]+", " ", item.description.lower()).strip()[:60]


def compare_quotes(quotes: list[SupplierQuote]) -> QuoteComparison:
    names = [q.supplier.name or f"supplier_{i + 1}" for i, q in enumerate(quotes)]
    rows: dict[str, ComparisonRow] = {}
    for name, quote in zip(names, quotes, strict=True):
        for item in quote.items:
            key = _item_key(item)
            row = rows.setdefault(key, ComparisonRow(key=key, description=item.description, offers=[]))
            row.offers.append(
                ComparedOffer(supplier=name, unit_price=item.unit_price, amount=item.amount,
                              lead_time_days=item.lead_time_days)
            )
    for row in rows.values():
        priced = [o for o in row.offers if o.unit_price is not None]
        if priced:
            row.best_supplier = min(priced, key=lambda o: o.unit_price).supplier  # type: ignore[arg-type,return-value]
    totals = {n: (q.total if q.total is not None else q.computed_subtotal) for n, q in zip(names, quotes, strict=True)}
    priced_totals = {n: t for n, t in totals.items() if t is not None}
    currencies = {q.currency for q in quotes if q.currency}
    return QuoteComparison(
        currency_mismatch=len(currencies) > 1,
        rows=list(rows.values()),
        supplier_totals=totals,
        cheapest_supplier=min(priced_totals, key=priced_totals.__getitem__) if priced_totals else None,
    )


ROOT_MODEL = SupplierQuote
LINE_ITEM_MODEL = QuoteLineItem
LINE_ITEMS_FIELD = "items"
CSV_COLUMNS = [
    "item_code", "description", "brand_model", "unit", "qty", "unit_price", "amount",
    "lead_time_days", "page", "arithmetic_ok",
]
