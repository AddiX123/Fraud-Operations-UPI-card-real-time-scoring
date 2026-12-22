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
| Expected cost | INR 27,100 (8 false alerts × INR 200; 51 missed × INR 500) |
| Live replay: events scored / alerts | 15,809 / 146 |
| Live vs. offline precision / recall | identical (0.945 / 0.730) |
| Per-event latency p95 (features + batch scoring) | 0.30 ms |
| Redis queue wait p95 | 0 ms |
| Max |probability - calibrated| offline vs. live | 0.0 |

Test split: 15,809 events, 197 frauds. Train/valid/test are time-based (first 60% /
next 20% / last 20% of the 90-day window), not random, because fraud clusters in the
final days of the window.

### Why cost-sensitive learning, not SMOTE

The business cost is asymmetric: a missed fraud costs INR 500, a false alert costs
INR 200. The primary strategy is cost-sensitive learning (CatBoost with `class_weight`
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
make api      # FastAPI on :9101 with the trained model + warmup (binds 0.0.0.0 for LAN UI)
make tui      # terminal console: live feed, alarm modal, local PIN verification
make test     # 13 unit tests (~16s): 12 pass; the Redis consumer test skips when
              # 127.0.0.1:6399 is unavailable. Start Redis on 6399 for 13/13.
```

`make demo` is reproducible from a cold Redis: it regenerates the data, retrains,
replays the live split through Redis Streams, and rewrites `reports/` and `artifacts/`.

### API

```bash
make api        # 0.0.0.0:9101; prints the LAN URL
make api-local  # 127.0.0.1:9101 only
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

`http://127.0.0.1:9101/ui` — a single-page operations console and fraud playbook (no build step).

**Console.** A held-out queue (one account-takeover fraud, two legitimate clears) with the raw event, editable amount/channel/timestamp/customer/device, and context fields (merchant, MCC risk, country, entry mode, 3-D Secure, beneficiary). Scoring shows the risk meter against the cost-optimal threshold, material SHAP reason codes, top contributions, latency, and the exact JSON sent to `/score`. Ground truth is revealed only after the decision. The API scores against its frozen warmup snapshot without mutating live feature state, so repeated scores are deterministic; the Redis stream consumer commits each event (the stateful path). If the API is unreachable, the console shows an offline banner and an error state instead of failing silently.

**Playbook.** An editorial guide for two audiences: customers spotting fraud on a statement (amount/velocity, merchant mismatches, timing/context, sanity checks) and India-specific first actions (lock funds, preserve proof, bank dispute, 1930 / cybercrime.gov.in, Sanchar Saathi Chakshu within 30 days, RBI Ombudsman via cms.rbi.org.in after 30 days). It also maps the product target — prevent, intercept, contain — against what this build actually implements, with an architecture diagram, measured test-split results, and a model card/limits list. The console's "Open the fraud sample" and "Open a legit clear" actions deep-link into the scorer.

## Terminal UI

`make tui` opens a Hermes-style terminal console (Textual). It loads the committed model and warmup, then runs a synthetic demo feed by default (1,500 events, 60 ms/event). It shows a live table, the latest transaction's risk/threshold, risk bar, reason codes, SHAP contributions, latency, and the alert state. When a fraud signal fires, a full-screen alarm modal appears with a bell/flash and asks for a local verification PIN.

Commands in the bottom input: `help`, `pause`, `resume`, `rescan`, `pin`, `alert`, `clear`, `quit`. The first alarm can set the PIN; `pin` changes it. The PIN is 4–16 characters and stays in memory. It is not the OS lock-screen password — a terminal/app cannot read that, and the prompt says so. After three wrong attempts the alarm locks and asks you to dismiss it. Set `FRAUD_TUI_PIN` if you want to provide it without putting it in shell history.

Replay a JSONL export instead of the demo:

```bash
.venv/bin/python -m fraud_engine.tui --file events.jsonl
.venv/bin/python -m fraud_engine.tui --rows 400 --rate 0.02
```

The TUI needs `artifacts/model.joblib` and `artifacts/warmup.joblib`; if missing, run `make demo` first. This is a local demo/replay console; the live Redis Streams path is the production-like event path (`make demo` / stream consumer). The TUI is host-local; the web UI is for other devices.

**LAN access.** `make api` binds `0.0.0.0:9101` and prints the LAN URL; other devices on the same trusted network can open `http://<host-ip>:9101/ui`. Allow port 9101 in the host firewall. Use `make api-local` for host-only. There is no auth; do not expose this service to the internet.

## Deploy

The static showcase is live at
https://addix123.github.io/Fraud-Operations-UPI-card-real-time-scoring/
GitHub Pages is enabled with source `gh-pages` / `/ (root)`. The workflow
`.github/workflows/deploy-pages.yml` publishes `site/` to `gh-pages` on every
push to main, and Pages rebuilds automatically. The page is static: it shows
precomputed held-out results and the playbook, and cannot score new transactions.

The full API + UI is CI-built but not publicly hosted yet. Docker and Render
configs are included, and `.github/workflows/ci.yml` builds the image and
smoke-tests `/health`, `/`, `/api`, and `/score` on every push, so the Docker
path is verified before it reaches a host.

Run it locally:

```bash
docker build -t fraud-ui .
docker run --rm -p 9101:9101 fraud-ui
# open http://127.0.0.1:9101/  (UI) or /ui
```

Or connect the repo to Render; `render.yaml` defines a Docker web service with
a `/health` check, and the app binds to `$HOST:$PORT`. The image includes
`artifacts/model.joblib` and `artifacts/warmup.joblib`. Redis is only needed
for the stream/demo path, not the single-event API or UI.

**CI.** On every push/PR, `ci.yml` runs the unit tests, starts the API, runs
`scripts/smoke.py` against `/health`, `/`, `/api`, and `/score`, then builds
the Docker image and runs the same smoke test inside the container. A green
Docker job means the image a host would run is validated.

## Observability

- `prometheus/prometheus.yml` scrapes `127.0.0.1:9101/metrics`.
- `dashboards/fraud_dashboard.json` has panels for events/alerts by channel, scoring
  latency histograms, decision latency, queue depth/pending, and threshold/cost.
- Run Prometheus with `--config-file=prometheus/prometheus.yml` and point Grafana at
  it; import the dashboard JSON.

## Tests

`tests/test_engine.py` covers feature causality, cost-threshold behavior under
changed costs, model comparison, stream handling, and alerting.
`tests/test_api.py` covers `/`, `/api`, `/health`, and a scoring call.
`tests/test_tui.py` covers the TUI's PIN/risk-bar/time helpers.
12/13 pass (~16s) without Redis; the stream consumer test skips when
`127.0.0.1:6399` is unavailable. Start Redis on 6399 and all 13 pass.

## Limitations / honest notes

- **Synthetic data.** The generator models six fraud patterns and hard-legitimate
  rows; it is a portfolio/architecture demonstration, not a production fraud model.
  Real deployment needs labeled transaction data, drift monitoring, and online
  retraining.
- **Synthetic amount shortcut.** The generator rounds some legitimate amounts to
  the nearest 100, and the model can use `is_round_amount` as a shortcut in this
  demo. The reported metrics reflect that synthetic structure; they are not
  evidence of production performance.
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
  api.py       # FastAPI /, /api, /score, /health, /metrics, /ui
  tui.py         # Textual terminal console: live feed, alarm modal, local PIN
  web/         # index.html (operations console + fraud playbook) + samples.json
  demo.py      # end-to-end reproducible pipeline
tests/
  __init__.py
  test_engine.py
  test_api.py
  test_tui.py
scripts/smoke.py
artifacts/     # model.joblib, CS/SMOTE models, warmup.joblib (generated)
reports/       # summary.json, comparisons.json, threshold_sweep.json,
               # alerts_sample.csv, eval_sample.csv, alerts.jsonl, live_predictions.jsonl
prometheus/    # prometheus.yml
dashboards/    # fraud_dashboard.json
site/          # static GitHub Pages showcase (playbook + precomputed results)
.github/workflows/ci.yml, deploy-pages.yml
Dockerfile, render.yaml, .dockerignore, Makefile, requirements.txt
```
