"""End-to-end demo: data -> features -> training -> evaluation -> Redis Streams
live scoring with SHAP explanations -> reports.

Run:
    python -m fraud_engine.demo
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import CostConfig, DataConfig, EngineConfig
from .engine import FraudEngine
from .explain import TransactionExplainer
from .features import FEATURES, build_features
from .model import (
    compare_models,
    evaluate,
    score_frame,
    train_model,
    train_smote_model,
)
from .stream import FraudStreamConsumer, RedisStreamBus
from .synthetic import COLUMNS, generate_dataset, summary as dataset_summary


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _payload(rec: dict) -> dict:
    """Convert a dataframe row to a JSON-serialisable stream event."""
    out: dict = {}
    for k in COLUMNS:
        v = rec.get(k, "")
        if k == "ts":
            out[k] = float(pd.Timestamp(v).timestamp())
            continue
        if v is None:
            out[k] = ""
            continue
        if isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        elif isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        else:
            try:
                if pd.isna(v):
                    out[k] = ""
                    continue
            except (TypeError, ValueError):
                pass
            out[k] = v
    for k in ("amount", "lat", "lon"):
        try:
            out[k] = float(out[k])
        except (TypeError, ValueError):
            out[k] = 0.0
    return out


def _alerts_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_json(path, lines=True)
    except ValueError:
        return pd.DataFrame()


def run(args: argparse.Namespace) -> dict:
    out = Path(args.out)
    art = Path(args.artifacts)
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    cost = CostConfig()
    cfg = EngineConfig(redis_url=args.redis_url)
    timings: dict[str, float] = {}

    # ---------------------------------------------------------------- data
    t0 = time.perf_counter()
    df = generate_dataset(DataConfig(n_transactions=args.transactions, seed=args.seed))
    timings["data_generation_s"] = round(time.perf_counter() - t0, 2)
    ds = dataset_summary(df)
    print(f"[data] {ds['rows']:,} rows | {ds['fraud_rows']:,} fraud ({ds['fraud_rate']:.3%})")
    print(f"[data] fraud types: {ds['fraud_by_type']}")

    # -------------------------------------------------------------- features
    t0 = time.perf_counter()
    feats = build_features(df)
    timings["feature_build_s"] = round(time.perf_counter() - t0, 2)
    X = feats[FEATURES].to_numpy(dtype=float)
    y = feats["is_fraud"].to_numpy(dtype=int)
    n = len(feats)
    n_train, n_valid = int(n * 0.60), int(n * 0.80)
    print(f"[features] {X.shape[0]:,} rows x {X.shape[1]} features in {timings['feature_build_s']}s")

    # -------------------------------------------------------------- training
    t0 = time.perf_counter()
    model_cs = train_model(
        X[:n_train], y[:n_train], X[n_train:n_valid], y[n_train:n_valid],
        EngineConfig(), cost, seed=args.seed,
    )
    model_smote = train_smote_model(
        X[:n_train], y[:n_train], X[n_train:n_valid], y[n_train:n_valid],
        EngineConfig(), cost, seed=args.seed,
    )
    timings["training_s"] = round(time.perf_counter() - t0, 2)

    # Pick the imbalance strategy on validation, never on test. A small
    # margin is required so the simpler, non-resampled model wins ties/noise.
    min_improvement = 0.005
    valid_cs = score_frame(model_cs, X[n_train:n_valid])["risk"].to_numpy()
    valid_sm = score_frame(model_smote, X[n_train:n_valid])["risk"].to_numpy()
    pr_cs = float(average_precision_score(y[n_train:n_valid], valid_cs))
    pr_sm = float(average_precision_score(y[n_train:n_valid], valid_sm))
    if pr_sm > pr_cs + min_improvement:
        model, deployed = model_smote, "smote"
    else:
        model, deployed = model_cs, "cost_sensitive"

    joblib.dump(model_cs, art / "model_catboost_cs.joblib")
    joblib.dump(model_smote, art / "model_catboost_smote.joblib")
    joblib.dump(model, art / "model.joblib")
    joblib.dump(feats.iloc[:n_valid][COLUMNS], art / "warmup.joblib")
    print(f"[deploy] imbalance_strategy={deployed} "
          f"(valid PR-AUC cost_sensitive={pr_cs:.4f}, smote={pr_sm:.4f})")
    print(f"[train] threshold={model.threshold:.4f}  budget_threshold={model.budget_threshold:.4f} "
          f"({timings['training_s']}s) -> {art / 'model.joblib'}")

    # ------------------------------------------------------------ offline eval
    t0 = time.perf_counter()
    X_test, y_test = X[n_valid:], y[n_valid:]
    test_scores = score_frame(model, X_test)
    risk_test = test_scores["risk"].to_numpy()
    test_probs = test_scores["probability"].to_numpy()
    offline = evaluate(y_test, risk_test, model.threshold, cost, probabilities=test_probs)
    offline_at_budget = evaluate(
        y_test, risk_test, model.budget_threshold, cost, probabilities=test_probs
    )
    sweep = []
    for rate in (0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20):
        k = max(1, int(rate * len(risk_test)))
        t = float(np.sort(risk_test)[-k])
        r = evaluate(y_test, risk_test, t, cost, probabilities=test_probs)
        sweep.append(
            {
                "alert_budget": rate,
                "threshold": t,
                "alerts": r["alerts"],
                "precision": r["precision"],
                "recall": r["recall"],
                "fpr": r["fpr"],
                "cost": r["cost"],
            }
        )
    _write_json(out / "threshold_sweep.json", sweep)
    timings["offline_eval_s"] = round(time.perf_counter() - t0, 2)
    print(f"[offline] PR-AUC={offline['pr_auc']:.4f}  recall={offline['recall']:.3f}  "
          f"precision={offline['precision']:.3f}  alerts={offline['alerts']:,}  "
          f"FPR={offline['fpr']:.4%}  cost=₹{offline['cost']:,.0f}")

    # ------------------------------------------------------- model comparison
    t0 = time.perf_counter()
    comparisons = compare_models(
        model, X[:n_train], y[:n_train], X[n_train:n_valid], y[n_train:n_valid],
        X_test, y_test, cost, seed=args.seed, smote_max_rows=args.smote_rows,
    )
    timings["comparison_s"] = round(time.perf_counter() - t0, 2)
    cs_test = score_frame(model_cs, X_test)
    sm_test = score_frame(model_smote, X_test)
    comparisons["imbalance_strategy_full_data"] = {
        "cost_sensitive": evaluate(
            y_test, cs_test["risk"], model_cs.threshold, cost, probabilities=cs_test["probability"]
        ),
        "smote": evaluate(
            y_test, sm_test["risk"], model_smote.threshold, cost, probabilities=sm_test["probability"]
        ),
        "valid_pr_auc": {"cost_sensitive": pr_cs, "smote": pr_sm},
        "selected_on_valid": deployed,
        "note": ("full training set, CatBoost, early stopping; validation selection with a "
                 f"{min_improvement:.3f} minimum-improvement margin (simpler model otherwise)"),
    }
    _write_json(out / "comparisons.json", comparisons)

    def _compare_line(name, value):
        if isinstance(value, dict) and "smote" in value and "cost_sensitive_controlled" in value:
            return (f"{name}: SMOTE {value['smote']['pr_auc']:.4f} / "
                    f"cost-sensitive {value['cost_sensitive_controlled']['pr_auc']:.4f}")
        if isinstance(value, dict) and "cost_sensitive" in value and "smote" in value:
            return (f"{name}: CS {value['cost_sensitive']['pr_auc']:.4f} / "
                    f"SMOTE {value['smote']['pr_auc']:.4f} "
                    f"(selected: {value['selected_on_valid']})")
        return f"{name}: PR-AUC={value.get('pr_auc', float('nan')):.4f}"

    print("[compare] " + " | ".join(_compare_line(k, v) for k, v in comparisons.items()))

    # ------------------------------------------------------------------- live
    engine = FraudEngine(model)
    engine.warmup(feats.iloc[:n_valid])
    bus = RedisStreamBus(cfg.redis_url, cfg.stream)
    bus.r.delete(cfg.stream, cfg.alert_stream)
    bus.ensure_group(cfg.group)
    alert_path = out / "alerts.jsonl"
    pred_path = out / "live_predictions.jsonl"
    for p in (alert_path, pred_path):
        if p.exists():
            p.unlink()

    consumer = FraudStreamConsumer(
        engine, bus, cfg.group, "demo-worker-1",
        alert_path=str(alert_path), predictions_path=str(pred_path),
        block_ms=2000, batch=200,
    )
    live_df = feats.iloc[n_valid:n_valid + args.live_events]
    events = [_payload(rec) for rec in live_df.to_dict("records")]

    stop = threading.Event()
    thread = threading.Thread(target=consumer.run_forever, args=(stop,), daemon=True)
    t0 = time.perf_counter()
    thread.start()
    for i in range(0, len(events), args.batch):
        bus.publish_many(events[i:i + args.batch])
    publish_s = time.perf_counter() - t0
    deadline = time.perf_counter() + 300
    while consumer.processed < len(events) and time.perf_counter() < deadline:
        time.sleep(0.05)
    t_done = time.perf_counter()
    stop.set()
    thread.join(timeout=10)
    timings["live_produce_s"] = round(publish_s, 2)
    timings["live_end_to_end_s"] = round(t_done - t0, 2)

    live: dict = {"scored": int(consumer.processed), "errors": int(consumer.errors),
                  "published": len(events), "pending": bus.pending_count(cfg.group)}
    preds = (pd.read_json(pred_path, lines=True)
             if pred_path.exists() and pred_path.stat().st_size else pd.DataFrame())
    if len(preds):
        live.update(evaluate(preds["label"].astype(int), preds["risk_score"].astype(float),
                            model.threshold, cost, probabilities=preds["probability"].astype(float)))
        live["scored"] = int(len(preds))
        live["throughput_events_per_sec"] = round(len(preds) / max(t_done - t0, 1e-9), 1)
        live["latency_p50_ms"] = round(float(preds["latency_ms"].quantile(0.50)), 3)
        live["latency_p95_ms"] = round(float(preds["latency_ms"].quantile(0.95)), 3)
        live["latency_p99_ms"] = round(float(preds["latency_ms"].quantile(0.99)), 3)
        live["latency_max_ms"] = round(float(preds["latency_ms"].max()), 3)
        if "queue_ms" in preds.columns:
            live["queue_p95_ms"] = round(float(preds["queue_ms"].quantile(0.95)), 2)
            live["batch_p95_ms"] = round(float(preds["batch_ms"].quantile(0.95)), 2)
        off = pd.DataFrame({
            "txn_id": live_df["txn_id"].iloc[:len(preds)].to_numpy(),
            "offline_probability": test_probs[:len(preds)],
        })
        merged = preds.merge(off, on="txn_id", how="left")
        live["max_abs_prob_diff_vs_offline"] = round(float(
            (merged["probability"] - merged["offline_probability"]).abs().max()
        ), 8)
        live["prob_corr_vs_offline"] = round(float(merged["probability"].corr(merged["offline_probability"])), 8)
    _write_json(out / "live_metrics.json", live)
    print(f"[live] scored={live['scored']:,} alerts={live.get('alerts', 0):,} "
          f"precision={live.get('precision', 0):.3f} recall={live.get('recall', 0):.3f} "
          f"p95={live.get('latency_p95_ms', 0):.2f}ms "
          f"queue_p95={live.get('queue_p95_ms', 0):.1f}ms "
          f"max|dProb|={live.get('max_abs_prob_diff_vs_offline', float('nan')):.2e}")

    # -------------------------------------------------------------- explanations
    explainer = TransactionExplainer(model.forest, model.baselines, model.feature_names)
    test_feats = feats.iloc[n_valid:n_valid + len(y_test)]
    fraud_idx = np.where(y_test == 1)[0]
    legit_idx = np.where(y_test == 0)[0]
    rng = np.random.default_rng(args.seed)
    pick = np.concatenate([
        rng.choice(fraud_idx, min(100, len(fraud_idx)), replace=False),
        rng.choice(legit_idx, min(100, len(legit_idx)), replace=False),
    ])
    rows = []
    for i in pick:
        i = int(i)
        rec = test_feats.iloc[i].to_dict()
        features = {f: float(rec[f]) for f in FEATURES}
        txn = {k: rec.get(k, "") for k in COLUMNS}
        txn["ts"] = float(pd.Timestamp(rec["ts"]).timestamp())
        prob = float(test_scores["probability"].iloc[i])
        risk = float(test_scores["risk"].iloc[i])
        expl = explainer.explain(txn, features, prob, risk, model.threshold,
                                positive_only=False, material_reasons=False)
        rows.append({
            "txn_id": rec["txn_id"],
            "is_fraud": int(rec["is_fraud"]),
            "fraud_type": rec.get("fraud_type", ""),
            "channel": rec["channel"],
            "amount": float(rec["amount"]),
            "probability": round(prob, 6),
            "risk_score": round(risk, 6),
            "alert": int(risk >= model.threshold),
            "top_reason_codes": " | ".join(r["code"] for r in expl["reason_codes"]),
            "reason_details": " ~~ ".join(r["detail"] for r in expl["reason_codes"]),
        })
    pd.DataFrame(rows).to_csv(out / "eval_sample.csv", index=False)

    # --------------------------------------------------------------- alerts CSV
    alerts = _alerts_frame(alert_path)
    if len(alerts):
        keep = alerts.head(200).copy()
        rc_lists = keep["reason_codes"].tolist()

        def codes(rc):
            return " | ".join(str(x.get("code", "")) for x in rc) if isinstance(rc, list) else ""

        def details(rc):
            return " ~~ ".join(f"{x.get('code')}: {x.get('detail')}" for x in rc[:3]) if isinstance(rc, list) else ""

        keep["reason_codes"] = [codes(x) for x in rc_lists]
        keep["reason_details"] = [details(x) for x in rc_lists]
        keep["ts"] = pd.to_datetime(keep["ts"], unit="s", utc=True)
        cols = [
            "txn_id", "ts", "channel", "amount", "risk_score", "probability", "threshold",
            "alert", "label", "reason_codes", "reason_details", "latency_ms", "queue_ms",
        ]
        keep = keep[[c for c in cols if c in keep.columns]]
        keep.to_csv(out / "alerts_sample.csv", index=False)

    # ----------------------------------------------------------------- prom
    (out / "prometheus.txt").write_text(engine.metrics_text(), encoding="utf-8")

    # ----------------------------------------------------------------- summary
    summary_payload = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "dataset": ds,
        "model": model.meta,
        "offline_test": offline,
        "offline_at_budget_0_5pct": offline_at_budget,
        "threshold_sweep": sweep,
        "comparisons": comparisons,
        "live_stream": live,
        "timings_s": timings,
        "config": {
            "cost": {"false_positive": cost.false_positive, "false_negative": cost.false_negative},
            "ensemble": {"supervised": cfg.weight_supervised, "isolation": cfg.weight_isolation},
            "redis_url": cfg.redis_url,
        },
    }
    _write_json(out / "summary.json", summary_payload)
    (out / "README.txt").write_text(
        "Reports:\n"
        "  summary.json              dataset/model/live metrics, timings, config\n"
        "  comparisons.json          rules / IsolationForest / supervised / ensemble / SMOTE\n"
        "  live_metrics.json         streaming end-to-end results + consistency check\n"
        "  alerts.jsonl              every alert with full SHAP reason codes\n"
        "  alerts_sample.csv         up to 200 alerts for inspection\n"
        "  eval_sample.csv           200 labelled test rows (fraud+legit) with reason codes\n"
        "  live_predictions.jsonl    per-event streaming predictions (demo ground truth only)\n"
        "  prometheus.txt            Prometheus text-export snapshot\n",
        encoding="utf-8",
    )

    print("\n=== result ===")
    print(f"offline: PR-AUC {offline['pr_auc']:.4f} | recall {offline['recall']:.3f} | "
          f"precision {offline['precision']:.3f} | alerts {offline['alerts']:,} | "
          f"cost ₹{offline['cost']:,.0f}")
    sm = comparisons.get("smote_vs_cost_sensitive", {})
    if "smote" in sm:
        s, c = sm["smote"], sm["cost_sensitive_controlled"]
        print(f"SMOTE vs cost-sensitive (same budget): PR-AUC {s['pr_auc']:.4f} vs "
              f"{c['pr_auc']:.4f} | recall {s['recall']:.3f} vs {c['recall']:.3f} | "
              f"precision {s['precision']:.3f} vs {c['precision']:.3f}")
    print(f"live: scored {live['scored']:,} | alerts {live.get('alerts', 0):,} | "
          f"precision {live.get('precision', 0):.3f} | recall {live.get('recall', 0):.3f}")
    print(f"reports written to {out.resolve()}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and demo the fraud engine end-to-end")
    parser.add_argument("--transactions", type=int, default=80_000)
    parser.add_argument("--live-events", type=int, default=16_000)
    parser.add_argument("--smote-rows", type=int, default=40_000)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="reports")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--redis-url", default=EngineConfig().redis_url)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
