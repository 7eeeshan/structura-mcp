"""Construction comparisons that work on already-parsed documents (no pages charged).

* ``diff_boq`` lines up two revisions of a Bill of Quantities and reports what was added,
  removed or changed (quantity, rate, amount, unit or wording), with the money effect.
* ``quote_against_boq`` checks a supplier quote against the bill it prices: lines the quote
  leaves out, extra lines, quantities or units that differ, and the quote total against the bill.

Lines are matched by item code first; lines without a usable code are matched by their
description (exact after normalising, then the closest wording above a similarity threshold).
"""

from __future__ import annotations

import re
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from src.schemas.boq import BillOfQuantities, BoQLineItem
from src.schemas.quote import QuoteLineItem, SupplierQuote

SIMILAR = 0.82  # description similarity needed to pair lines that have no common item code
QTY_TOLERANCE = Decimal("0.005")  # relative difference below which two quantities count as equal


def _code(code: str | None) -> str | None:
    if not code:
        return None
    cleaned = re.sub(r"\s+", "", code).upper().rstrip(".")
    return cleaned or None


def _words(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _unit(unit: str | None) -> str:
    u = re.sub(r"[^a-z0-9]+", "", (unit or "").lower())
    return {"sqm": "m2", "m²": "m2", "cum": "m3", "m³": "m3", "no": "nr", "nos": "nr", "number": "nr",
            "each": "nr", "ea": "nr", "lm": "m", "rm": "m", "lumpsum": "ls", "item": "ls", "sum": "ls"}.get(u, u)


def _num(v: Decimal | None) -> float | None:
    return None if v is None else float(v)


def _same(a: Decimal | None, b: Decimal | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a == b:
        return True
    scale = max(abs(a), abs(b))
    return scale > 0 and abs(a - b) / scale <= QTY_TOLERANCE


def _pair(left: list[Any], right: list[Any]) -> tuple[list[tuple[Any, Any]], list[Any], list[Any]]:
    """Match items by code, then exact wording, then closest wording. Returns pairs, left-only, right-only."""
    pairs: list[tuple[Any, Any]] = []
    free_right = list(right)

    def take(pred) -> Any | None:
        for i, r in enumerate(free_right):
            if pred(r):
                return free_right.pop(i)
        return None

    unmatched: list[Any] = []
    for item in left:
        code = _code(item.item_code)
        hit = take(lambda r, c=code: c is not None and _code(r.item_code) == c) if code else None
        if hit is None:
            unmatched.append(item)
        else:
            pairs.append((item, hit))
    still: list[Any] = []
    for item in unmatched:
        words = _words(item.description)
        hit = take(lambda r, w=words: w != "" and _words(r.description) == w)
        if hit is None:
            still.append(item)
        else:
            pairs.append((item, hit))
    left_only: list[Any] = []
    for item in still:
        words = _words(item.description)
        best, best_score = None, 0.0
        for r in free_right:
            score = SequenceMatcher(None, words, _words(r.description)).ratio()
            if score > best_score:
                best, best_score = r, score
        if best is not None and best_score >= SIMILAR:
            free_right.remove(best)
            pairs.append((item, best))
        else:
            left_only.append(item)
    return pairs, left_only, free_right


def _sum(values: list[Decimal | None]) -> Decimal:
    return sum((v for v in values if v is not None), Decimal(0))


# ---------------------------------------------------------------------------
# Bill revisions
# ---------------------------------------------------------------------------
def _line(item: BoQLineItem) -> dict[str, Any]:
    return {"item_code": item.item_code, "description": item.description, "unit": item.unit,
            "qty": _num(item.qty), "rate": _num(item.rate), "amount": _num(item.amount), "section": item.section}


def diff_boq(old: BillOfQuantities, new: BillOfQuantities) -> dict[str, Any]:
    pairs, removed, added = _pair(old.items, new.items)
    rows: list[dict[str, Any]] = []
    changed = 0
    for a, b in pairs:
        what = [f for f, x, y in (("qty", a.qty, b.qty), ("rate", a.rate, b.rate), ("amount", a.amount, b.amount))
                if not _same(x, y)]
        if _unit(a.unit) != _unit(b.unit):
            what.append("unit")
        if _words(a.description) != _words(b.description):
            what.append("description")
        delta = (b.amount or Decimal(0)) - (a.amount or Decimal(0))
        if what:
            changed += 1
        rows.append({"status": "changed" if what else "same", "changes": what, "old": _line(a), "new": _line(b),
                     "qty_change": _num(b.qty - a.qty) if a.qty is not None and b.qty is not None else None,
                     "amount_change": float(delta)})
    for a in removed:
        rows.append({"status": "removed", "changes": [], "old": _line(a), "new": None, "qty_change": None,
                     "amount_change": -float(a.amount or 0)})
    for b in added:
        rows.append({"status": "added", "changes": [], "old": None, "new": _line(b), "qty_change": None,
                     "amount_change": float(b.amount or 0)})
    old_total, new_total = _sum([i.amount for i in old.items]), _sum([i.amount for i in new.items])
    currency = new.currency or old.currency
    return {
        "currency": currency,
        "currency_mismatch": bool(old.currency and new.currency and old.currency != new.currency),
        "summary": {"lines_old": len(old.items), "lines_new": len(new.items), "added": len(added),
                    "removed": len(removed), "changed": changed, "unchanged": len(pairs) - changed,
                    "total_old": float(old_total), "total_new": float(new_total),
                    "total_change": float(new_total - old_total)},
        "rows": [r for r in rows if r["status"] != "same"] + [r for r in rows if r["status"] == "same"],
    }


# ---------------------------------------------------------------------------
# Quote against the bill it prices
# ---------------------------------------------------------------------------
def _qline(item: QuoteLineItem) -> dict[str, Any]:
    return {"item_code": item.item_code, "description": item.description, "unit": item.unit, "qty": _num(item.qty),
            "unit_price": _num(item.unit_price), "amount": _num(item.amount)}


def quote_against_boq(boq: BillOfQuantities, quote: SupplierQuote) -> dict[str, Any]:
    pairs, missing, extra = _pair(boq.items, quote.items)
    rows: list[dict[str, Any]] = []
    qty_issues = unit_issues = 0
    for b, q in pairs:
        problems = []
        if b.qty is not None and q.qty is not None and not _same(b.qty, q.qty):
            problems.append("qty")
            qty_issues += 1
        if b.unit and q.unit and _unit(b.unit) != _unit(q.unit):
            problems.append("unit")
            unit_issues += 1
        priced = q.amount if q.amount is not None else (q.qty * q.unit_price if q.qty is not None and q.unit_price is not None else None)
        at_bill_qty = b.qty * q.unit_price if b.qty is not None and q.unit_price is not None else None
        rows.append({"status": "check" if problems else "ok", "problems": problems, "bill": _line(b), "quote": _qline(q),
                     "qty_difference": _num(q.qty - b.qty) if b.qty is not None and q.qty is not None else None,
                     "quote_amount": _num(priced), "price_at_bill_qty": _num(at_bill_qty)})
    for b in missing:
        rows.append({"status": "missing", "problems": ["not in quote"], "bill": _line(b), "quote": None,
                     "qty_difference": None, "quote_amount": None, "price_at_bill_qty": None})
    for q in extra:
        rows.append({"status": "extra", "problems": ["not in bill"], "bill": None, "quote": _qline(q),
                     "qty_difference": None, "quote_amount": _num(q.amount), "price_at_bill_qty": None})
    order = {"missing": 0, "check": 1, "extra": 2, "ok": 3}
    rows.sort(key=lambda r: order[r["status"]])
    covered = sum((r["price_at_bill_qty"] or 0) for r in rows if r["status"] in ("ok", "check"))
    quote_total = quote.total if quote.total is not None else quote.computed_subtotal
    return {
        "supplier": quote.supplier.name,
        "currency": quote.currency or boq.currency,
        "currency_mismatch": bool(quote.currency and boq.currency and quote.currency != boq.currency),
        "summary": {"bill_lines": len(boq.items), "quoted": len(pairs), "missing_from_quote": len(missing),
                    "extra_in_quote": len(extra), "qty_differences": qty_issues, "unit_differences": unit_issues,
                    "coverage_pct": round(100 * len(pairs) / len(boq.items), 1) if boq.items else None,
                    "quote_total": _num(quote_total), "quote_priced_at_bill_qty": round(covered, 3)},
        "rows": rows,
    }
