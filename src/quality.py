"""Per-line confidence and user corrections.

Every extracted line gets a confidence (0-1) and plain reasons when it deserves a look, so a
person checks the few doubtful lines instead of the whole bill. Corrections people make are
saved against their account (90 days) and counted per field, so the reader can be improved
where it goes wrong most.
"""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any

from src.extractors.deterministic import KNOWN_UNITS, normalize_unit
from src.schemas import resolve_schema
from src.schemas.common import amounts_agree

REVIEW_BELOW = 0.8
CORRECTION_TTL_S = 90 * 24 * 3600
CORRECTION_KEEP = 2000  # per account

# The money fields of each schema's lines: (quantity, rate, amount).
ARITHMETIC = {
    "boq": ("qty", "rate", "amount"),
    "invoice": ("qty", "unit_price", "net_amount"),
    "quote": ("qty", "unit_price", "amount"),
}
LUMP_UNITS = {"item", "ls", "sum", "lot", "prov", "ps", "pc sum", "lump sum", "set"}
_TRAILING_NUMBER = re.compile(r"\s\d[\d,]*(?:\.\d+)?\s*$")


def _dec(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _check_line(schema: str, line: dict[str, Any], llm_pages: set[int]) -> tuple[float, list[str]]:
    score, reasons = 1.0, []
    text_key = "name" if schema == "spec_sheet" else "description"
    text = str(line.get(text_key) or "").strip()
    if len(text) < 3:
        score -= 0.3
        reasons.append("The description is missing or very short.")
    elif _TRAILING_NUMBER.search(text) and schema != "spec_sheet":
        score -= 0.15
        reasons.append("A number may have been joined onto the end of the description.")

    unit = line.get("unit")
    if unit:
        norm = normalize_unit(unit)
        if norm not in KNOWN_UNITS:
            score -= 0.15
            reasons.append(f"The unit '{unit}' isn't one I recognise.")

    if schema in ARITHMETIC:
        q_key, r_key, a_key = ARITHMETIC[schema]
        qty, rate, amount = _dec(line.get(q_key)), _dec(line.get(r_key)), _dec(line.get(a_key))
        agree = amounts_agree(qty, rate, amount)
        if agree is False:
            score -= 0.45
            reasons.append("Quantity × rate doesn't equal the amount.")
        elif amount is not None and (qty is None or rate is None):
            if str(normalize_unit(unit) or "").lower() not in LUMP_UNITS:
                score -= 0.15
                reasons.append("The amount has no quantity or rate beside it.")
        elif amount is None and qty is not None and rate is not None:
            score -= 0.1
            reasons.append("There is a quantity and rate but no amount.")
        for key, value in ((q_key, qty), (r_key, rate), (a_key, amount)):
            if value is not None and value < 0:
                score -= 0.2
                reasons.append(f"The {key.replace('_', ' ')} is negative.")
    elif schema == "spec_sheet" and not str(line.get("value") or "").strip():
        score -= 0.4
        reasons.append("The value is missing.")

    page = line.get("page")
    if page in llm_pages:
        score = min(score, 0.85)
        reasons.append("This page was read by the AI fallback, so give it a glance.")
    return round(max(0.05, min(1.0, score)), 2), reasons


def line_checks(schema: str, document: dict[str, Any], llm_pages: list[int] | None = None) -> dict[str, Any]:
    """Confidence and reasons for every line of a parsed document."""
    spec = resolve_schema(schema)
    if spec is None:
        return {"lines": [], "lines_to_check": 0, "review_below": REVIEW_BELOW}
    pages = set(llm_pages or [])
    out = []
    for i, line in enumerate(document.get(spec.line_items_field) or []):
        conf, reasons = _check_line(spec.name, line, pages)
        out.append({"index": i, "confidence": conf, "reasons": reasons})
    return {
        "field": spec.line_items_field,
        "lines": out,
        "lines_to_check": sum(1 for x in out if x["confidence"] < REVIEW_BELOW),
        "review_below": REVIEW_BELOW,
    }


async def save_corrections(redis: Any, key_id: str, schema: str, sha256: str | None,
                           changes: list[dict[str, Any]]) -> int:
    """Keep a person's corrections for 90 days and count them per schema field."""
    if not changes:
        return 0
    now = int(time.time())
    own = f"corrections:{key_id}"
    pipe = redis.pipeline()
    for c in changes:
        record = {"t": now, "schema": schema, "sha256": sha256, "index": c.get("index"),
                  "field": c.get("field"), "before": c.get("before"), "after": c.get("after")}
        pipe.lpush(own, json.dumps(record, default=str))
        pipe.hincrby("corrections:fields", f"{schema}:{c.get('field')}", 1)
    pipe.ltrim(own, 0, CORRECTION_KEEP - 1)
    pipe.expire(own, CORRECTION_TTL_S)
    await pipe.execute()
    return len(changes)
