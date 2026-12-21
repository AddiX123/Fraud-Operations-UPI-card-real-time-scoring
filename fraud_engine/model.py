"""Modelling: cost-sensitive supervised ensemble + Isolation Forest.

Class imbalance is handled with cost-sensitive learning (balanced tree weights)
rather than resampling. A SMOTE variant is still trained and benchmarked so the
trade-off is measured instead of asserted. Scores are combined by rank, then
calibrated with isotonic regression on a time-based validation split, and the
decision threshold is chosen by minimising expected business cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer

from .config import CostConfig, EngineConfig
from .features import FEATURES


@dataclass
class FraudModel:
    forest: Any
    iso: IsolationForest | None
    sup_q: QuantileTransformer
    if_q: QuantileTransformer
    calibrator: IsotonicRegression
    threshold: float            # deployed risk-score threshold (continuous)
    probability_threshold: float
    budget_threshold: float     # risk-score threshold for the 0.5% alert budget
    budget_probability_threshold: float
    feature_names: list
    baselines: dict
    w_supervised: float
    w_isolation: float
    meta: dict


# ---------------------------------------------------------------------- scores
def _raw_components(model: FraudModel, X: np.ndarray) -> dict:
    sup_raw = model.forest.predict_proba(X)[:, 1]
    sup_q = model.sup_q.transform(sup_raw.reshape(-1, 1))[:, 0]
    if model.w_isolation > 0 and model.iso is not None:
        iso_raw = -model.iso.score_samples(X)
        if_q = model.if_q.transform(iso_raw.reshape(-1, 1))[:, 0]
        risk = model.w_supervised * sup_q + model.w_isolation * if_q
    else:
        iso_raw = np.zeros(len(X))
        if_q = np.zeros(len(X))
        risk = sup_q
    return {
        "supervised_prob": sup_raw,
        "isolation_score": iso_raw,
        "sup_q": sup_q,
        "if_q": if_q,
        "risk": risk,
    }


def score_frame(model: FraudModel, X: np.ndarray) -> pd.DataFrame:
    """Risk score + calibrated probability for a feature matrix."""
    out = _raw_components(model, X)
    out["probability"] = model.calibrator.predict(out["risk"])
    return pd.DataFrame(
        {
            "risk": out["risk"],
            "probability": out["probability"],
            "supervised_prob": out["supervised_prob"],
            "isolation_score": out["isolation_score"],
            "sup_q": out["sup_q"],
            "if_q": out["if_q"],
        },
        index=getattr(X, "index", None),
    )


# ------------------------------------------------------------------- training
def _quantile(values: np.ndarray, seed: int) -> QuantileTransformer:
    return QuantileTransformer(
        output_distribution="uniform",
        n_quantiles=min(1000, max(10, len(values))),
        random_state=seed,
    ).fit(np.asarray(values).reshape(-1, 1))


def _cost_threshold(y: np.ndarray, prob: np.ndarray, cost: CostConfig) -> tuple[float, int, float]:
    """Threshold minimising FP*cost_fp + FN*cost_fn (ties favour more alerts)."""
    order = np.argsort(-np.asarray(prob), kind="mergesort")
    p = np.asarray(prob)[order]
    yy = np.asarray(y)[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    n_pos = float(yy.sum())
    costs = fp * cost.false_positive + (n_pos - tp) * cost.false_negative
    best = int(np.argmin(costs))
    if best >= len(p) - 1:
        # Alert everything: threshold just below the lowest score.
        threshold = float(p[-1]) - 1e-12
    else:
        threshold = float((p[best] + p[best + 1]) / 2.0)
    return threshold, int(best + 1), float(costs[best])


def _threshold_for_fpr(y: np.ndarray, prob: np.ndarray, target_fpr: float) -> float:
    order = np.argsort(-np.asarray(prob), kind="mergesort")
    p = np.asarray(prob)[order]
    yy = np.asarray(y)[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    n_neg = float(len(yy) - yy.sum())
    fpr = fp / n_neg if n_neg else np.zeros_like(fp, dtype=float)
    ok = np.where(fpr <= target_fpr)[0]
    if len(ok) == 0:
        return 1.1
    k = int(ok[-1]) + 1
    if k >= len(p):
        return float(p[0])
    return float((p[k - 1] + p[k]) / 2.0)


def _threshold_for_budget(y: np.ndarray, prob: np.ndarray, budget: float) -> float:
    k = max(1, int(round(budget * len(prob))))
    return float(np.sort(np.asarray(prob))[-k])


def _fit_calibrator(raw_valid: np.ndarray, y_valid: np.ndarray):
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    cal.fit(raw_valid, y_valid)
    return cal


def _finalize_model(
    forest,
    iso,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: EngineConfig,
    cost: CostConfig,
    seed: int,
    backend: str,
    n_estimators: int,
    extra_meta: dict | None = None,
) -> FraudModel:
    """Quantiles, validation-weighted blend, calibration, thresholds, baselines."""
    sup_q = _quantile(forest.predict_proba(X_train)[:, 1], seed)
    if_q = _quantile(-iso.score_samples(X_train), seed)

    sup_valid_q = sup_q.transform(forest.predict_proba(X_valid)[:, 1].reshape(-1, 1))[:, 0]
    if_valid_q = if_q.transform(-iso.score_samples(X_valid).reshape(-1, 1))[:, 0]

    # Choose the ensemble weight on validation (never on test) by PR-AUC.
    weight_rows = []
    best_w, best_pr = cfg.weight_supervised, -1.0
    for w in (1.0, 0.9, 0.8, 0.65, 0.5, 0.35):
        risk_w = w * sup_valid_q + (1.0 - w) * if_valid_q
        pr_w = float(average_precision_score(y_valid, risk_w))
        weight_rows.append({"weight_supervised": w, "weight_isolation": round(1.0 - w, 2), "valid_pr_auc": pr_w})
        if pr_w > best_pr:
            best_pr, best_w = pr_w, w
    w_supervised = best_w
    w_isolation = 1.0 - best_w

    raw_valid = w_supervised * sup_valid_q + w_isolation * if_valid_q
    calibrator = _fit_calibrator(raw_valid, y_valid)
    # Decision thresholds live on the continuous ensemble risk score; the
    # calibrated probability is monotonic in risk but isotonic output is
    # step-wise, which would make alert budgets ambiguous due to ties.
    threshold, _, _ = _cost_threshold(y_valid, raw_valid, cost)
    budget_threshold = _threshold_for_budget(y_valid, raw_valid, budget=0.005)
    prob_valid = calibrator.predict(raw_valid)
    alert_probs = prob_valid[raw_valid >= threshold]
    budget_probs = prob_valid[raw_valid >= budget_threshold]
    probability_threshold = float(alert_probs.min()) if len(alert_probs) else float(
        calibrator.predict(np.array([threshold], dtype=float))[0]
    )
    budget_probability_threshold = float(budget_probs.min()) if len(budget_probs) else float(
        calibrator.predict(np.array([budget_threshold], dtype=float))[0]
    )

    baselines = {}
    count_features = {
        "cnt_5m_user", "cnt_1h_user", "cnt_24h_user", "distinct_cards_24h_user",
        "distinct_merchants_24h_user", "cnt_1h_card", "cnt_24h_card",
        "distinct_merchants_1h_card", "device_cnt_24h", "countries_24h",
        "beneficiary_cnt_24h", "merchant_cnt_1h",
    }
    for i, name in enumerate(FEATURES):
        col = X_train[:, i]
        # Count features: use the p95 as the "normal" reference (median is 0
        # for most users and makes reason codes uninformative).
        baselines[name] = float(np.percentile(col, 95) if name in count_features else np.median(col))

    meta = {
        "n_train": int(len(y_train)),
        "n_valid": int(len(y_valid)),
        "fraud_rate_train": float(np.mean(y_train)),
        "backend": backend,
        "weights": {"supervised": w_supervised, "isolation": w_isolation},
        "weight_search": weight_rows,
        "threshold_cost": threshold,
        "probability_threshold": probability_threshold,
        "threshold_budget_0_5pct": budget_threshold,
        "budget_probability_threshold": budget_probability_threshold,
        "costs": {"false_positive": cost.false_positive, "false_negative": cost.false_negative},
    }
    meta.update(extra_meta or {})
    meta.setdefault(
        "forest_estimators",
        extra_meta.get("catboost_best_iteration") if backend == "catboost" else n_estimators,
    )
    meta.setdefault("class_weight", "balanced" if backend == "catboost" else "balanced_subsample")
    meta.setdefault("catboost_best_iteration", None)

    # n_jobs=-1 speeds up fitting but adds thread-pool overhead per single
    # transaction; inference is latency-critical, so serve single-threaded.
    if backend != "catboost":
        forest.n_jobs = 1
    iso.n_jobs = 1
    return FraudModel(
        forest=forest,
        iso=iso,
        sup_q=sup_q,
        if_q=if_q,
        calibrator=calibrator,
        threshold=threshold,
        probability_threshold=probability_threshold,
        budget_threshold=budget_threshold,
        budget_probability_threshold=budget_probability_threshold,
        feature_names=list(FEATURES),
        baselines=baselines,
        w_supervised=w_supervised,
        w_isolation=w_isolation,
        meta=meta,
    )


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: EngineConfig | None = None,
    cost: CostConfig | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> FraudModel:
    cfg = cfg or EngineConfig()
    cost = cost or CostConfig()
    n_estimators = 300
    backend = "catboost"
    if verbose:
        if backend == "catboost":
            print("[train] CatBoost cost-sensitive (balanced class weights, early stopping) ...")
        else:
            print(f"[train] ExtraTrees cost-sensitive ({n_estimators} trees) on {len(y_train):,} rows ...")
    if backend == "catboost":
        forest = CatBoostClassifier(
            iterations=600,
            learning_rate=0.08,
            depth=6,
            l2_leaf_reg=3.0,
            auto_class_weights="Balanced",
            verbose=False,
            random_seed=seed,
            thread_count=-1,
        )
        forest.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=100)
        best_iter = int(forest.get_best_iteration())
    else:
        forest = ExtraTreesClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        forest.fit(X_train, y_train)
        best_iter = None

    if verbose:
        print("[train] IsolationForest on ...")
    iso = IsolationForest(
        n_estimators=300,
        max_samples=1024,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X_train)

    return _finalize_model(
        forest, iso, X_train, y_train, X_valid, y_valid, cfg, cost, seed, backend, n_estimators,
        {"catboost_best_iteration": best_iter},
    )


def train_smote_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: EngineConfig | None = None,
    cost: CostConfig | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> FraudModel:
    """SMOTE + CatBoost, finalized the same way as the cost-sensitive model.

    The demo trains both and selects on validation PR-AUC, so the imbalance
    strategy is measured rather than assumed.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    cfg = cfg or EngineConfig()
    cost = cost or CostConfig()
    if verbose:
        print("[train] CatBoost + SMOTE (balanced, early stopping) ...")
    pipe = ImbPipeline(
        [
            ("smote", SMOTE(random_state=seed, k_neighbors=5)),
            (
                "catboost",
                CatBoostClassifier(
                    iterations=600,
                    learning_rate=0.08,
                    depth=6,
                    l2_leaf_reg=3.0,
                    verbose=False,
                    random_state=seed,
                    thread_count=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train, catboost__eval_set=(X_valid, y_valid), catboost__early_stopping_rounds=100)
    forest = pipe.named_steps["catboost"]
    best_iter = int(forest.get_best_iteration())

    if verbose:
        print("[train] IsolationForest on ...")
    iso = IsolationForest(
        n_estimators=300,
        max_samples=1024,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X_train)

    return _finalize_model(
        forest, iso, X_train, y_train, X_valid, y_valid, cfg, cost, seed, "catboost", 300,
        {
            "imbalance_strategy": "smote",
            "class_weight": "smote",
            "catboost_best_iteration": best_iter,
        },
    )


# ----------------------------------------------------------------- evaluation
def evaluate(
    y: np.ndarray,
    score: np.ndarray,
    threshold: float,
    cost: CostConfig | None = None,
    probabilities: np.ndarray | None = None,
) -> dict:
    """Evaluate decisions on `score` (higher = riskier) with AUC on probabilities."""
    cost = cost or CostConfig()
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    prob = np.asarray(score if probabilities is None else probabilities, dtype=float)
    pred = score >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    base_rate = float(y.mean()) if len(y) else 0.0
    out = {
        "threshold": float(threshold),
        "alerts": int(pred.sum()),
        "alert_rate": float(pred.mean()) if len(pred) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "lift": float(precision / base_rate) if base_rate else 0.0,
        "cost": float(fp * cost.false_positive + fn * cost.false_negative),
        "false_positive_cost": float(fp * cost.false_positive),
        "false_negative_cost": float(fn * cost.false_negative),
    }
    if len(np.unique(y)) == 2:
        out["pr_auc"] = float(average_precision_score(y, prob))
        out["roc_auc"] = float(roc_auc_score(y, prob))
    else:
        out["pr_auc"] = float("nan")
        out["roc_auc"] = float("nan")
    return out


def evaluate_at(y, prob, threshold: float, cost: CostConfig | None = None) -> dict:
    return evaluate(y, prob, threshold, cost)


def pr_at_budget(y, prob, budget: float = 0.005, cost: CostConfig | None = None) -> dict:
    """Metrics when alerting on the top `budget` fraction of scores."""
    prob = np.asarray(prob, dtype=float)
    t = _threshold_for_budget(y, prob, budget)
    return evaluate(y, prob, t, cost)


def fpr_at_threshold(y, prob, fpr_target: float = 0.005) -> float:
    t = _threshold_for_fpr(y, prob, fpr_target)
    return evaluate(y, prob, t)["fpr"]


# ------------------------------------------------------------------ baselines
def rule_score(df: pd.DataFrame) -> np.ndarray:
    """Deterministic rule baseline: velocity, amount, device, geo, MCC, payee."""
    s = (
        0.45 * (df["cnt_1h_user"] >= 5).to_numpy(dtype=float)
        + 0.35 * (df["amount_ratio_user"] >= 6).to_numpy(dtype=float)
        + 0.35 * (df["new_device"] == 1).to_numpy(dtype=float)
        + 0.45 * (df["impossible_travel"] == 1).to_numpy(dtype=float)
        + 0.25 * (df["mcc_risk"] >= 0.5).to_numpy(dtype=float)
        + 0.25 * (df["is_new_beneficiary"] == 1).to_numpy(dtype=float)
    )
    return s


def _calibrated_scores(
    raw_valid: np.ndarray,
    y_valid: np.ndarray,
    raw_test: np.ndarray,
    cost: CostConfig,
) -> tuple[np.ndarray, float, IsotonicRegression]:
    cal = _fit_calibrator(raw_valid, y_valid)
    prob_valid = cal.predict(raw_valid)
    threshold, _, _ = _cost_threshold(y_valid, prob_valid, cost)
    prob_test = cal.predict(raw_test)
    return prob_test, threshold, cal


def compare_models(
    model: FraudModel,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cost: CostConfig,
    seed: int = 42,
    smote_max_rows: int = 40_000,
) -> dict:
    """Benchmark rules / Isolation Forest / supervised / ensemble / SMOTE."""
    out: dict[str, dict] = {}

    # 1) rule baseline (same features, deterministic rules, calibrated + cost-tuned)
    rule_valid = rule_score(_df_from_features(X_valid, model.feature_names))
    rule_test = rule_score(_df_from_features(X_test, model.feature_names))
    prob_test, threshold, _ = _calibrated_scores(rule_valid, y_valid, rule_test, cost)
    out["rule_baseline"] = evaluate(y_test, prob_test, threshold, cost)
    out["rule_baseline"]["threshold"] = threshold

    # 2) Isolation Forest only
    if_valid = model.if_q.transform(-model.iso.score_samples(X_valid).reshape(-1, 1))[:, 0]
    if_test = model.if_q.transform(-model.iso.score_samples(X_test).reshape(-1, 1))[:, 0]
    prob_if, threshold_if, _ = _calibrated_scores(if_valid, y_valid, if_test, cost)
    out["isolation_forest_only"] = evaluate(y_test, prob_if, threshold_if, cost)

    # 3) Supervised only
    sup_valid = model.forest.predict_proba(X_valid)[:, 1]
    sup_test = model.forest.predict_proba(X_test)[:, 1]
    prob_sup, threshold_sup, _ = _calibrated_scores(sup_valid, y_valid, sup_test, cost)
    out["supervised_only"] = evaluate(y_test, prob_sup, threshold_sup, cost)

    # 4) Ensemble (the deployed model): decisions on risk, AUC on probability
    ens = score_frame(model, X_test)
    out["ensemble"] = evaluate(
        y_test, ens["risk"].to_numpy(), model.threshold, cost, probabilities=ens["probability"]
    )

    # 5) SMOTE vs cost-sensitive (subsample for runtime)
    out["smote_vs_cost_sensitive"] = _smote_experiment(
        X_train, y_train, X_valid, y_valid, X_test, y_test, cost, seed, smote_max_rows
    )
    return out


def _df_from_features(X: np.ndarray, feature_names: list) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(X), columns=feature_names)


def _smote_experiment(
    X_train, y_train, X_valid, y_valid, X_test, y_test, cost: CostConfig, seed: int, max_rows: int
) -> dict:
    """Controlled SMOTE vs cost-sensitive test: identical subsample and budget.

    Same 40k subsample and 200-iteration CatBoost budget for both arms; this
    isolates the effect of resampling rather than the learner or the data size.
    """
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline

    rng = np.random.default_rng(seed)
    X_tr, y_tr = np.asarray(X_train), np.asarray(y_train)
    if len(y_tr) > max_rows:
        pos = np.where(y_tr == 1)[0]
        neg = np.where(y_tr == 0)[0]
        keep_neg = rng.choice(neg, size=max_rows - len(pos), replace=False)
        idx = np.concatenate([pos, keep_neg])
        X_tr, y_tr = X_tr[idx], y_tr[idx]

    clf_kwargs = dict(
        iterations=200, learning_rate=0.08, depth=6, l2_leaf_reg=3.0,
        verbose=False, random_state=seed, thread_count=-1,
    )

    cs = CatBoostClassifier(auto_class_weights="Balanced", **clf_kwargs)
    cs.fit(X_tr, y_tr)
    prob_cs, threshold_cs, _ = _calibrated_scores(
        cs.predict_proba(X_valid)[:, 1], y_valid, cs.predict_proba(X_test)[:, 1], cost
    )
    result_cs = evaluate(y_test, prob_cs, threshold_cs, cost)
    result_cs["name"] = "cost_sensitive_controlled"

    pipe = ImbPipeline(
        [
            ("smote", SMOTE(random_state=seed, k_neighbors=5)),
            ("catboost", CatBoostClassifier(**clf_kwargs)),
        ]
    )
    pipe.fit(X_tr, y_tr)
    prob_smote, threshold_smote, _ = _calibrated_scores(
        pipe.predict_proba(X_valid)[:, 1], y_valid, pipe.predict_proba(X_test)[:, 1], cost
    )
    result_smote = evaluate(y_test, prob_smote, threshold_smote, cost)
    result_smote["name"] = "smote_plus_cost_sensitive"

    return {
        "smote": result_smote,
        "cost_sensitive_controlled": result_cs,
        "train_rows_used": int(len(y_tr)),
        "note": "same 40k subsample and 200 trees; isolates the effect of SMOTE",
    }
