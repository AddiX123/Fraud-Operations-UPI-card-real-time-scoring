Reports:
  summary.json              dataset/model/live metrics, timings, config
  comparisons.json          rules / IsolationForest / supervised / ensemble / SMOTE
  live_metrics.json         streaming end-to-end results + consistency check
  alerts.jsonl              every alert with full SHAP reason codes
  alerts_sample.csv         up to 200 alerts for inspection
  eval_sample.csv           200 labelled test rows (fraud+legit) with reason codes
  live_predictions.jsonl    per-event streaming predictions (demo ground truth only)
  prometheus.txt            Prometheus text-export snapshot
