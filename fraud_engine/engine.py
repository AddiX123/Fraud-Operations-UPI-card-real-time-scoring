"""Online scoring engine: features -> ensemble -> calibrated probability ->
SHAP reason codes for flagged transactions, with Prometheus metrics.

Scoring is batched for the streaming path: scikit-learn's per-call overhead for
one row is ~10 ms per model, so single-row inference would waste ~90% of the
budget on dispatch. The consumer scores a batch of events in one call while
still computing features strictly in event order (causal).
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
from prometheus_client import Counter, Histogram, generate_latest

from .explain import TransactionExplainer
from .features import FEATURES, FeatureEngine, normalize_txn
from .model import FraudModel, score_frame

events_total = Counter("fraud_engine_events_total", "Transactions scored", ["channel"])
alerts_total = Counter("fraud_engine_alerts_total", "Alerts raised", ["channel"])
scoring_seconds = Histogram(
    "fraud_engine_scoring_seconds",
    "Per-event feature/explanation latency (seconds)",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
batch_seconds = Histogram(
    "fraud_engine_batch_seconds",
    "Batch scoring latency (seconds)",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
risk_scores = Histogram(
    "fraud_engine_risk_score",
    "Deployed risk score",
    buckets=(0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
errors_total = Counter("fraud_engine_errors_total", "Scoring errors")


class FraudEngine:
    def __init__(
        self,
        model: FraudModel,
        threshold: float | None = None,
        explainer: TransactionExplainer | None = None,
        explain: bool = True,
    ):
        self.model = model
        self.threshold = float(threshold if threshold is not None else model.threshold)
        self.explainer = explainer or TransactionExplainer(
            model.forest, model.baselines, model.feature_names
        )
        self.explain_enabled = explain
        self.fe = FeatureEngine()
        self._fe_snapshot = None
        self.n_scored = 0
        self.n_alerts = 0
        self.last_latency_ms = 0.0

    def warmup(self, df) -> None:
        """Prime the online feature state with history (no scoring/side effects)."""
        from .features import replay_features

        replay_features(df, self.fe)
        self._fe_snapshot = copy.deepcopy(self.fe)

    # ------------------------------------------------------------------ public
    def score_batch(
        self,
        txns: list[dict],
        explain: bool | None = None,
        commit: bool = True,
    ) -> list[dict]:
        """Score events in order, in one model call per batch.

        commit=False scores against the warmup snapshot and leaves the live
        feature state untouched (on-demand API); the streaming path uses
        commit=True so each event becomes history for the next one.
        """
        if not txns:
            return []
        do_explain = self.explain_enabled if explain is None else explain
        normalized = [normalize_txn(t) for t in txns]
        fe = self.fe if commit else copy.deepcopy(
            self._fe_snapshot if self._fe_snapshot is not None else self.fe
        )

        t_start = time.perf_counter()
        features_list: list[dict[str, float]] = []
        feat_times: list[float] = []
        for txn in normalized:
            t0 = time.perf_counter()
            features_list.append(fe.transform(txn))
            feat_times.append(time.perf_counter() - t0)

        X = np.asarray([[feat[f] for f in FEATURES] for feat in features_list], dtype=float)
        out = score_frame(self.model, X)
        probs = out["probability"].to_numpy()
        risks = out["risk"].to_numpy()
        sups = out["supervised_prob"].to_numpy()
        isos = out["isolation_score"].to_numpy()

        results: list[dict] = []
        for i, txn in enumerate(normalized):
            te = time.perf_counter()
            flagged = bool(risks[i] >= self.threshold)
            reasons: list[dict] = []
            contributions: list[dict] = []
            if flagged and do_explain and self.explainer is not None:
                expl = self.explainer.explain(
                    txn,
                    features_list[i],
                    float(probs[i]),
                    float(risks[i]),
                    self.threshold,
                    positive_only=True,
                )
                reasons = expl["reason_codes"]
                contributions = expl["contributions"]
            results.append(
                {
                    "txn_id": txn.get("txn_id"),
                    "ts": txn.get("ts"),
                    "channel": txn["channel"],
                    "amount": txn["amount"],
                    "risk_score": float(risks[i]),
                    "probability": float(probs[i]),
                    "supervised_prob": float(sups[i]),
                    "isolation_score": float(isos[i]),
                    "threshold": self.threshold,
                    "probability_threshold": float(
                        getattr(self.model, "probability_threshold", self.threshold)
                    ),
                    "alert": flagged,
                    "reason_codes": reasons,
                    "contributions": contributions,
                    "latency_ms": (feat_times[i] + (time.perf_counter() - te)) * 1000.0,
                    "batch_ms": (time.perf_counter() - t_start) * 1000.0,
                }
            )
            self.n_scored += 1
            if flagged:
                self.n_alerts += 1
            events_total.labels(channel=txn["channel"]).inc()
            if flagged:
                alerts_total.labels(channel=txn["channel"]).inc()
            risk_scores.observe(float(risks[i]))

        batch_seconds.observe((time.perf_counter() - t_start))
        for r in results:
            scoring_seconds.observe(r["latency_ms"] / 1000.0)
        if results:
            self.last_latency_ms = float(np.mean([r["latency_ms"] for r in results]))
        return results

    def score(self, txn: dict, explain: bool | None = None, commit: bool = True) -> dict:
        """Score a single transaction.

        The streaming fallback commits state; the API passes commit=False so
        repeated on-demand scores are deterministic against the warmup.
        """
        return self.score_batch([txn], explain=explain, commit=commit)[0]

    def metrics_text(self) -> str:
        return generate_latest().decode("utf-8")
