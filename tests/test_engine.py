"""Unit tests for causality, features, reason codes, thresholds and the
Redis Streams consumer (skipped when Redis is not reachable)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud_engine.config import CostConfig, DataConfig, EngineConfig
from fraud_engine.engine import FraudEngine
from fraud_engine.explain import TransactionExplainer
from fraud_engine.features import FEATURES, FeatureEngine, build_features
from fraud_engine.model import _cost_threshold, train_model
from fraud_engine.stream import FraudStreamConsumer, RedisStreamBus
from fraud_engine.synthetic import COLUMNS, generate_dataset


def txn(ts: float, amount: float, cust: str = "C1", device: str = "D1",
        card: str = "C1", merchant: str = "M1", lat: float = 0.0, lon: float = 0.0) -> dict:
    return {
        "ts": ts, "channel": "CARD", "customer_id": cust, "amount": amount,
        "merchant_id": merchant, "mcc_risk": 0.2, "country": "IN",
        "lat": lat, "lon": lon, "device_id": device, "card_token": card,
        "entry_mode": "ecom", "is_3ds": 1, "auth_success": 1, "beneficiary": "",
    }


class FeatureTests(unittest.TestCase):
    def test_velocity_windows_exclude_current(self):
        fe = FeatureEngine()
        f1 = fe.transform(txn(0, 100))
        f2 = fe.transform(txn(10, 100))
        f3 = fe.transform(txn(20, 100))
        self.assertEqual(f1["cnt_1h_user"], 0)
        self.assertEqual(f2["cnt_1h_user"], 1)
        self.assertEqual(f3["cnt_1h_user"], 2)
        self.assertEqual(f3["cnt_5m_user"], 2)

    def test_no_lookahead(self):
        events = [txn(i * 100, 100 * (i + 1)) for i in range(5)]
        full = FeatureEngine()
        feats = [full.transform(e) for e in events]
        partial = FeatureEngine()
        f1 = partial.transform(events[0])
        f2 = partial.transform(events[1])
        self.assertEqual(feats[1]["cnt_1h_user"], f2["cnt_1h_user"])
        self.assertAlmostEqual(feats[1]["amount_ratio_user"], f2["amount_ratio_user"], places=12)
        self.assertEqual(feats[4]["cnt_1h_user"], 4)

    def test_impossible_travel_feature(self):
        fe = FeatureEngine()
        fe.transform(txn(0, 100, lat=10.0, lon=10.0))
        f = fe.transform(txn(60, 200, lat=30.0, lon=70.0))  # ~2900 km in 1 min
        self.assertEqual(f["impossible_travel"], 1)
        self.assertGreater(f["implied_speed_kmh"], 1000)


class ReasonCodeTests(unittest.TestCase):
    def setUp(self):
        self.ex = TransactionExplainer.__new__(TransactionExplainer)
        self.ex.feature_names = list(FEATURES)
        self.ex.baselines = {f: 0.0 for f in FEATURES}
        self.ex.top_k = 5

    def test_velocity_reason(self):
        txn = {"customer_id": "C1", "device_id": "D1", "beneficiary": "b@bank",
               "amount": 5000, "mcc": "7995", "entry_mode": "ecom"}
        feats = {f: 0.0 for f in FEATURES}
        feats.update({"cnt_1h_user": 12.0, "cnt_24h_user": 30.0, "amount_ratio_user": 8.0})
        r = self.ex._build_reason(txn, feats, "cnt_1h_user", 12.0, 1.5)
        self.assertEqual(r["code"], "RC_VELOCITY_1H")
        self.assertIn("12", r["detail"])

    def test_travel_reason(self):
        txn = {"customer_id": "C1", "amount": 5000}
        feats = {f: 0.0 for f in FEATURES}
        feats.update({"impossible_travel": 1.0, "dist_prev_km": 2900.0,
                      "gap_prev_geo_s": 60.0, "implied_speed_kmh": 174000.0})
        r = self.ex._build_reason(txn, feats, "impossible_travel", 1.0, 2.0)
        self.assertEqual(r["code"], "RC_IMPOSSIBLE_TRAVEL")
        self.assertIn("km/h", r["detail"])

    def test_new_beneficiary_reason(self):
        txn = {"beneficiary": "new@bank", "amount": 900}
        feats = {f: 0.0 for f in FEATURES}
        feats.update({"is_new_beneficiary": 1.0})
        r = self.ex._build_reason(txn, feats, "is_new_beneficiary", 1.0, 0.8)
        self.assertEqual(r["code"], "RC_NEW_BENEFICIARY")
        self.assertIn("new@bank", r["detail"])


class ThresholdTests(unittest.TestCase):
    def test_cost_threshold_flips_with_costs(self):
        y = np.array([1, 0, 1])
        prob = np.array([0.9, 0.8, 0.7])
        t_fn, k_fn, _ = _cost_threshold(y, prob, CostConfig(false_positive=1, false_negative=1000))
        t_fp, k_fp, _ = _cost_threshold(y, prob, CostConfig(false_positive=1000, false_negative=1))
        self.assertLess(t_fn, t_fp)
        self.assertGreater(k_fn, k_fp)


class StubEngine:
    def score_batch(self, txns):
        out = []
        for t in txns:
            alert = float(t.get("amount", 0)) > 1000
            out.append({
                "txn_id": t.get("txn_id"), "ts": t.get("ts"),
                "channel": t.get("channel", "CARD"), "amount": t.get("amount"),
                "risk_score": 0.9 if alert else 0.1,
                "probability": 0.9 if alert else 0.1,
                "supervised_prob": 0.0, "isolation_score": 0.0,
                "threshold": 0.5, "probability_threshold": 0.5,
                "alert": alert,
                "reason_codes": [{"code": "RC_TEST"}] if alert else [],
                "contributions": [], "latency_ms": 0.01, "batch_ms": 1.0,
            })
        return out


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.bus = RedisStreamBus("redis://127.0.0.1:6399/0", "test:events")
        try:
            self.bus.r.ping()
        except Exception:
            self.skipTest("Redis not available on 127.0.0.1:6399")
        self.bus.r.delete(self.bus.stream, "test:alerts")
        self.bus.ensure_group("test-group")

    def test_consumer_batches_acks_and_alerts(self):
        with tempfile.TemporaryDirectory() as td:
            consumer = FraudStreamConsumer(
                StubEngine(), self.bus, "test-group", "c1",
                alert_path=str(Path(td) / "alerts.jsonl"),
                predictions_path=str(Path(td) / "preds.jsonl"),
                block_ms=200, batch=50,
            )
            events = [
                {"txn_id": f"t{i}", "amount": 2000 if i % 3 == 0 else 100,
                 "channel": "CARD", "is_fraud": int(i % 3 == 0)}
                for i in range(120)
            ]
            self.bus.publish_many(events)
            deadline = time.time() + 20
            while consumer.processed < len(events) and time.time() < deadline:
                consumer.run_once()
            self.assertEqual(consumer.processed, 120)
            self.assertEqual(consumer.errors, 0)
            self.assertEqual(self.bus.pending_count("test-group"), 0)

            with open(td + "/preds.jsonl") as fh:
                preds = [json.loads(line) for line in fh]
            self.assertEqual(len(preds), 120)
            self.assertEqual(sum(1 for p in preds if p["alert"]), 40)
            with open(td + "/alerts.jsonl") as fh:
                alerts = [json.loads(line) for line in fh]
            self.assertEqual(len(alerts), 40)
            self.assertTrue(all("label" in a for a in alerts))


class BatchConsistencyTests(unittest.TestCase):
    def test_batch_matches_single_scoring(self):
        df = generate_dataset(DataConfig(n_transactions=8000, seed=11))
        feats = build_features(df)
        X = feats[FEATURES].to_numpy(float)
        y = feats["is_fraud"].to_numpy(int)
        n = len(feats)
        n_train, n_valid = int(n * 0.6), int(n * 0.8)
        model = train_model(X[:n_train], y[:n_train], X[n_train:n_valid], y[n_train:n_valid],
                            EngineConfig(), CostConfig(), verbose=False)
        engine = FraudEngine(model)
        engine.warmup(feats.iloc[:n_valid])
        engine2 = FraudEngine(model)
        engine2.warmup(feats.iloc[:n_valid])

        events = []
        for rec in feats.iloc[n_valid:n_valid + 60].to_dict("records"):
            ev = {k: rec[k] for k in COLUMNS}
            ev["ts"] = float(pd.Timestamp(ev["ts"]).timestamp())
            events.append(ev)

        batch = engine.score_batch(events)
        singles = [engine2.score(e) for e in events]
        self.assertEqual(len(batch), len(singles))
        for b, s in zip(batch, singles):
            self.assertAlmostEqual(b["probability"], s["probability"], places=12)
            self.assertEqual(b["alert"], s["alert"])


if __name__ == "__main__":
    unittest.main()
