# Real-Time UPI & Card Fraud Detection Engine

Flags anomalous financial transactions in milliseconds, keeps false positives low for
legitimate users, and explains every alert with SHAP reason codes backed by the
customer's own history.

- **Models:** CatBoost cost-sensitive (deployed), Isolation Forest optional component,
  calibrated probability via isotonic regression.
- **Event path:** Redis Streams (consumer groups, batched reads, pending-entry tracking).
  Kafka was not available in this environment; the same contract maps to Kafka.
- **Explainability:** TreeSHAP per transaction, filtered to material reasons with
  concrete values vs. customer baselines.
- **Observability:** Prometheus metrics (`/metrics`), Grafana dashboard, alert/prediction
  JSONL, threshold sweep and model comparisons in `reports/`.

## Results (80k transactions, 1% fraud, seed 42)

| Metric | Value |
|---|---|
| Offline PR-AUC (test) | 0.8398 |
| Recall @ cost-optimal risk threshold | 0.730 |
| Precision @ that threshold | 0.945 |
| Alerts | 146 (0.92% of 15,809 test events) |
| False positive rate | 0.0512% |
| Expected cost | INR 27,100 (FP=15, FN=2,500) |
| Live replay: events scored / alerts | 15,809 / 146 |
| Live vs. offline precision / recall | identical (0.945 / 0.730) |
| Per-event latency p95 (features + batch scoring) | 0.30 ms |
| Redis queue wait p95 | 0 ms |
| Max |probability - calibrated| offline vs. live | 0.0 |

Test split: 15,809 events, 197 frauds. Train/valid/test are time-based (first 60% /
next 20% / last 20% of the 90-day window), not random, because fraud clusters in the
final days of the window.

### Why cost-sensitive learning, not SMOTE

The business cost is asymmetric: a missed fraud costs INR 2,500, a false alert costs
INR 15. The primary strategy is cost-sensitive learning (CatBoost with `class_weight`
tuned to the INR ratio), which trains on the real distribution.

SMOTE was run as a controlled benchmark on an identical 40k subsample with identical
200-iteration CatBoost budgets:

| Model | PR-AUC | Recall | Precision |
|---|---|---|---|
| SMOTE + CatBoost | 0.8467 | 0.831 | 0.770 |
| Cost-sensitive CatBoost | 0.8233 | 0.762 | 0.923 |

SMOTE lifts recall but costs precision (more false alerts). On the full 80k data,
validation PR-AUC was 0.8686 (cost-sensitive) vs. 0.8693 (SMOTE), a 0.0007 margin
inside the 0.005 selection margin, so the simpler, cheaper model ships:
**cost-sensitive**. The full-data test comparison is recorded in
`reports/comparisons.json` (`imbalance_strategy_full_data`): CS 0.8398 vs. SMOTE 0.8094.

The Isolation Forest blend was rejected: the validation weight search puts all weight
on the supervised model (w_sup=1.00, PR-AUC 0.8672; w_if=0). IF remains an optional
component and the `isolation_forest_only` baseline.

## Architecture

```
synthetic generator (6 fraud patterns + hard legit rows)
        |
        v
causal feature engine (43 features: velocity, amount ratios, robust z-scores,
device tenure, geo distance/implied speed) -- strictly no future data
        |
        v
CatBoost cost-sensitive + isotonic calibration -> continuous risk score
        |
        +--> decision threshold (cost-optimal, risk-space) -> alert
        |             +--> SHAP TreeSHAP -> material reason codes vs. baselines
        |
        +--> optional Isolation Forest component (weight 0 in the deployed model)
        |
        v
Redis Streams: events -> consumer group -> 200-event batches -> score ->
alerts/predictions JSONL -> XACK, pending count exposed
        |
        +--> Prometheus metrics -> /metrics -> Grafana dashboard
        |
        +--> FastAPI /score (single event, warmup prefix), /health, /metrics
```

Key implementation choices:

- **Risk-space thresholds.** Decisions use the continuous risk score (isotonic step
  ties would break alert budgets). The calibrated probability is exposed separately.
  `probability_threshold` is the minimum calibrated probability among validation
  alerts (0.3333 here) because the isotonic calibrator has flat regions; the decision
  threshold is `threshold_risk` (0.9897).
- **Causal features.** Velocity windows, device/geo baselines, and prior-transaction
  gaps use only events before the scored timestamp. A single txn scored after a
  warmup prefix must not use later history; the demo streams in timestamp order and
  the API smoke uses a test-split fraud after the warmup prefix.
- **Batching absorbs single-row overhead.** CatBoost with `n_jobs=1` is ~0.27 ms p50
  per row in the harness; the stream path scores 200 events per batch, giving
  0.30 ms p95 end-to-end per event including queueing.
- **Cold-start safe.** The demo deletes `fraud:events`/`fraud:alerts` and recreates
  the consumer group before consuming. The consumer also recreates the group if it
  sees `NOGROUP` (e.g., another process reset the stream), instead of crashing.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Redis Streams (the demo/deployment expects 127.0.0.1:6399/0)
redis-server --port 6399 --save "" --daemonize yes

make demo     # generate -> features -> train (CS vs SMOTE) -> evaluate -> live replay -> reports
make api      # FastAPI on :9101 with the trained model + warmup
make test     # 9 unit tests (~4s)
```

`make demo` is reproducible from a cold Redis: it regenerates the data, retrains,
replays the live split through Redis Streams, and rewrites `reports/` and `artifacts/`.

### API

```bash
make api   # http://127.0.0.1:9101
```

- `POST /score` body: `{"txn": { ...raw event... }}` (the event needs `ts`,
  `customer_id`, `card_id`, `channel`, `amount`, etc.).
- `GET /health` -> readiness, `threshold_risk`, `probability_threshold`, counters.
- `GET /metrics` -> Prometheus metrics (`fraud_engine_events_total`,
  `fraud_engine_alerts_total`, `fraud_engine_scoring_seconds_*`,
  `fraud_engine_decision_seconds_*`, ...).

Example (a known test-split fraud):

```bash
curl -s localhost:9101/score -H 'content-type: application/json' \
  -d '{"txn": {"txn_id":"TXN00063377","ts":1772105128.30791,"channel":"CARD",
               "customer_id":"C000123","card_id":"CARD001","amount":488.02, ...}}'
```

Response includes `alert`, `risk_score`, `probability`, `threshold`,
`reason_codes` (code, detail, contribution, severity) and per-feature SHAP
contributions.

## Web UI

`http://127.0.0.1:9101/ui` — a single-page operations console (no build step). It
lists curated held-out samples (one fraud alert, two legitimate clears), lets you
edit amount/channel/time/customer/card and score, and shows a risk meter against
the threshold, material SHAP reason codes, top SHAP contributions, and the exact
event JSON. The API scores against its warmup snapshot without mutating live
feature state, so repeated scores are deterministic; the Redis stream consumer
commits each event (the stateful path).

## Observability

- `prometheus/prometheus.yml` scrapes `127.0.0.1:9101/metrics`.
- `dashboards/fraud_dashboard.json` has panels for events/alerts by channel, scoring
  latency histograms, decision latency, queue depth/pending, and threshold/cost.
- Run Prometheus with `--config-file=prometheus/prometheus.yml` and point Grafana at
  it; import the dashboard JSON.

## Tests

`tests/test_engine.py` covers feature causality, cost-threshold behavior under
changed costs, model comparison, stream handling, and alerting. 9/9 pass
(~4.3s).

## Limitations / honest notes

- **Synthetic data.** The generator models six fraud patterns and hard-legitimate
  rows; it is a portfolio/architecture demonstration, not a production fraud model.
  Real deployment needs labeled transaction data, drift monitoring, and online
  retraining.
- **Redis Streams, not Kafka.** Kafka was unavailable; the consumer/group/batch
  design maps to Kafka consumer groups with the same semantics.
- **Single Redis instance**, no persistence in the demo (`--save ""`); AOF/RDB and
  clustering are production concerns.
- **Calibration is coarse.** Isotonic regression produces plateaus; the calibrated
  probability for some alerts is 0.3333 while the risk score is 0.99. Decisions use
  the risk threshold; use `probability` as a secondary signal only.
- **API input validation** is minimal (`txn` is a dict); a payload missing `ts`
  returns 500. The demo/smoke sends full events. Add strict schema validation for
  production.
- **Fixed warmup in the API.** `/score` scores against the frozen warmup and does
  not commit the event, so scoring a historical test event without its immediate
  predecessors can under-flag relative to the live stream (which commits state).
  The UI samples are chosen to alert/clear under that setup; for full recall use
  the stream/replay path.
- **Latency numbers** are for this hardware and batch size; the 0.30 ms p95 is
  amortized over a 200-event batch (single-row CatBoost ~0.27 ms p50 in the
  comparison harness). Multi-tenant/hard-real-time SLAs need load testing.
- No online retraining or adversarial/fraud-ring modeling yet.

## Layout

```
fraud_engine/
  synthetic.py  # 6 fraud patterns, hard legit rows, fixed seeds
  features.py  # causal feature engine, 43 features / 61 columns
  model.py     # CatBoost cost-sensitive, calibration, thresholds, comparisons
  explain.py   # TreeSHAP + reason codes vs. customer baselines
  stream.py    # Redis Streams bus/consumer, batches, JSONL, pending, NOGROUP recovery
  engine.py    # scoring, Prometheus counters/histograms
  api.py       # FastAPI /score (stateless), /health, /metrics, /ui
  web/         # index.html (operations console) + samples.json
  demo.py      # end-to-end reproducible pipeline
tests/test_engine.py
artifacts/     # model.joblib, CS/SMOTE models, warmup.joblib (generated)
reports/       # summary.json, comparisons.json, threshold_sweep.json,
               # alerts_sample.csv, eval_sample.csv, alerts.jsonl, live_predictions.jsonl
prometheus/    # prometheus.yml
dashboards/    # fraud_dashboard.json
Makefile, requirements.txt
```
