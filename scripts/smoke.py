#!/usr/bin/env python3
"""Smoke test a running fraud API: health, UI root, API metadata, and one score."""

import json
import sys
import urllib.request
from pathlib import Path

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:9101"
ROOT = Path(__file__).resolve().parents[1]


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as response:
        return response.status, response.read()


def post(path, payload):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


health_status, health_body = get("/health")
health = json.loads(health_body)
assert health_status == 200, (health_status, health_body)
assert health["ready"] is True, health

root_status, root_body = get("/")
assert root_status == 200, (root_status, root_body[:200])
assert b"Fraud usually announces" in root_body, root_body[:200]

api_status, api_body = get("/api")
api = json.loads(api_body)
assert api_status == 200 and api["ui"] == "/ui", (api_status, api)

samples = json.loads((ROOT / "fraud_engine/web/samples.json").read_text())
result = post("/score", {"txn": samples[0]})
assert "risk_score" in result and "alert" in result, result
assert isinstance(result["risk_score"], (int, float)), result

print(
    json.dumps(
        {
            "health": health,
            "root": "ok",
            "api": api,
            "score": {"alert": result["alert"], "risk": result["risk_score"]},
        },
        indent=2,
    )
)
