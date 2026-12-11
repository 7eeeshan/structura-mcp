"""Per-line confidence and saving corrections."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from src.main import create_app
from src.quality import line_checks
from tests.fixtures import samples


def _boq(items: list[dict]) -> dict:
    return {"items": items}


def test_clean_lines_are_confident_and_doubtful_ones_say_why() -> None:
    checks = line_checks("boq", _boq([
        {"item_code": "A1", "description": "Excavate to reduce levels", "unit": "m3", "qty": 120, "rate": 4.5, "amount": 540},
        {"item_code": "A2", "description": "Blinding concrete", "unit": "m2", "qty": 80, "rate": 3, "amount": 250},
        {"item_code": "A3", "description": "Preliminaries", "unit": "LS", "amount": 1500},
        {"item_code": "A4", "description": "Rebar 12mm 450", "unit": "kg", "qty": 10, "rate": 2, "amount": 20},
        {"item_code": "A5", "description": "Formwork", "unit": "zz", "qty": 5, "rate": 2, "amount": 10},
        {"item_code": "A6", "description": "Ok", "unit": "m", "amount": 10, "page": 2},
    ]), llm_pages=[2])
    by = {c["index"]: c for c in checks["lines"]}
    assert by[0]["confidence"] == 1.0 and by[0]["reasons"] == []
    assert by[1]["confidence"] < 0.6 and "rate" in by[1]["reasons"][0]
    assert by[2]["confidence"] == 1.0  # a lump sum needs no quantity
    assert by[3]["confidence"] < 1 and "joined" in by[3]["reasons"][0]
    assert "zz" in by[4]["reasons"][0]
    assert by[5]["confidence"] < 0.6 and any("AI" in r for r in by[5]["reasons"])
    assert checks["lines_to_check"] == 2 and checks["field"] == "items"


def test_parse_result_has_line_checks_and_corrections_are_saved(services) -> None:
    pdf, schema, expected = samples.boq_grid_multipage()
    with TestClient(create_app(services)) as client:
        key = client.post("/admin/keys", json={"customer": "qs-team", "plan": "prepaid", "credits": 20},
                          headers={"X-Admin-Token": "admin-secret"}).json()
        auth = {"Authorization": f"Bearer {key['api_key']}"}
        r = client.post("/v1/parse", headers=auth, files={"file": ("boq.pdf", pdf, "application/pdf")},
                        data={"schema": schema})
        assert r.status_code == 200, r.text
        body = r.json()
        checks = body["line_checks"]
        assert len(checks["lines"]) == len(body["document"]["items"]) and checks["lines_to_check"] == 0

        doc = body["document"]
        doc["items"][0]["amount"] = 1  # a person's slip: now qty x rate is off
        again = client.post("/v1/checks", json={"schema": "boq", "document": doc}).json()
        assert again["lines_to_check"] == 1 and again["lines"][0]["confidence"] < 0.6

        change = {"index": 0, "field": "amount", "before": 1, "after": 1250}
        assert client.post("/v1/corrections", json={"schema": "boq", "changes": [change]}).status_code == 401
        saved = client.post("/v1/corrections", headers=auth,
                            json={"schema": "boq", "sha256": body["sha256"], "changes": [change]})
        assert saved.status_code == 200 and saved.json()["saved"] == 1
        bad = client.post("/v1/corrections", headers=auth,
                          json={"schema": "boq", "changes": [{"index": 0, "field": "Amount; drop", "after": 1}]})
        assert bad.status_code in (400, 422)

    import asyncio

    async def stored() -> tuple[list, dict]:
        keys = [k async for k in services.redis.scan_iter("corrections:sk*")] or \
               [k async for k in services.redis.scan_iter("corrections:*") if not str(k).endswith("fields'")]
        own = [k for k in keys if b"fields" not in (k if isinstance(k, bytes) else k.encode())]
        rows = await services.redis.lrange(own[0], 0, -1)
        return [json.loads(x) for x in rows], await services.redis.hgetall("corrections:fields")

    rows, fields = asyncio.run(stored())
    assert rows[0]["field"] == "amount" and rows[0]["after"] == 1250
    assert any((k.decode() if isinstance(k, bytes) else k) == "boq:amount" for k in fields)
