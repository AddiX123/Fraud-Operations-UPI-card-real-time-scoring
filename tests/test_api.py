"""FastAPI route and scoring smoke tests (model artifacts are committed)."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from fraud_engine.api import create_app, load_engine

ROOT = Path(__file__).resolve().parents[1]


class ApiTests(unittest.TestCase):
    def test_routes_and_score(self):
        engine = load_engine(ROOT / "artifacts/model.joblib")
        client = TestClient(create_app(engine))

        root = client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("Fraud usually announces", root.text)

        api = client.get("/api")
        self.assertEqual(api.status_code, 200)
        self.assertEqual(api.json()["ui"], "/ui")

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["ready"])

        samples = json.loads((ROOT / "fraud_engine/web/samples.json").read_text())
        scored = client.post("/score", json={"txn": samples[0]})
        self.assertEqual(scored.status_code, 200)
        body = scored.json()
        self.assertIn("risk_score", body)
        self.assertIn("alert", body)
        self.assertGreaterEqual(body["risk_score"], engine.threshold)
        self.assertTrue(body["alert"])


if __name__ == "__main__":
    unittest.main()
