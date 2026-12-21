"""Central configuration for the fraud detection engine.

Everything that is a business decision (costs, thresholds, ensemble weights)
lives here so it can be tuned without touching code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostConfig:
    """Business costs used for cost-sensitive threshold selection (INR)."""

    false_positive: float = 200.0    # manual review + customer friction + liability
    false_negative: float = 500.0    # net fraud loss per missed transaction (after recovery)


@dataclass(frozen=True)
class EngineConfig:
    stream: str = "fraud:events"
    alert_stream: str = "fraud:alerts"
    group: str = "fraud-workers"
    consumer: str = "fraud-worker-1"
    redis_url: str = "redis://127.0.0.1:6399/0"
    threshold: float = 0.5          # fallback; the trained model overrides this
    shap_top_k: int = 5
    # Ensemble: supervised cost-sensitive model vs unsupervised anomaly detector.
    weight_supervised: float = 0.65
    weight_isolation: float = 0.35


@dataclass(frozen=True)
class DataConfig:
    n_transactions: int = 120_000
    fraud_rate: float = 0.01
    n_customers: int = 4_000
    days: int = 90
    seed: int = 42
