"""Real-time UPI & card fraud detection engine.

Pipeline: transaction event -> Redis Streams -> causal feature engine ->
cost-sensitive ensemble (ExtraTrees + Isolation Forest) -> isotonic-calibrated
probability -> SHAP reason codes for alerts -> alert stream/JSONL + Prometheus.
"""

from .config import CostConfig, DataConfig, EngineConfig
from .engine import FraudEngine
from .features import FEATURES, FeatureEngine, build_features
from .model import FraudModel, evaluate, score_frame, train_model
from .synthetic import generate_dataset, summary as dataset_summary

__version__ = "1.0.0"

__all__ = [
    "CostConfig",
    "DataConfig",
    "EngineConfig",
    "FraudEngine",
    "FraudModel",
    "FEATURES",
    "FeatureEngine",
    "build_features",
    "evaluate",
    "generate_dataset",
    "dataset_summary",
    "score_frame",
    "train_model",
    "__version__",
]
