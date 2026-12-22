"""FastAPI service: single-transaction scoring, Prometheus metrics, and a small web UI."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .engine import FraudEngine


class ScoreRequest(BaseModel):
    txn: dict


def create_app(engine: FraudEngine) -> FastAPI:
    app = FastAPI(
        title="UPI & Card Fraud Detection Engine",
        version="1.0.0",
        description="Real-time fraud scoring with SHAP reason codes and Prometheus metrics.",
    )
    web_dir = Path(__file__).resolve().parent / "web"

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "ready": engine is not None,
            "threshold_risk": engine.threshold,
            "probability_threshold": float(getattr(engine.model, "probability_threshold", engine.threshold)),
            "scored": engine.n_scored,
            "alerts": engine.n_alerts,
        }

    @app.post("/score")
    def score(req: ScoreRequest):
        if engine is None:
            raise HTTPException(status_code=503, detail="engine not ready")
        return engine.score(req.txn, commit=False)

    @app.get("/metrics")
    def metrics():
        if engine is None:
            raise HTTPException(status_code=503, detail="engine not ready")
        return PlainTextResponse(engine.metrics_text(), media_type="text/plain; version=0.0.4")

    @app.get("/ui")
    def ui():
        return FileResponse(web_dir / "index.html")

    @app.get("/samples")
    def samples(label: str | None = None):
        data = json.loads((web_dir / "samples.json").read_text())
        if label:
            data = [s for s in data if s.get("label") == label]
        return {"samples": data}

    @app.get("/")
    def root():
        return FileResponse(web_dir / "index.html")

    @app.get("/api")
    def api_info():
        return {
            "service": "upi-card-fraud-engine",
            "ui": "/ui",
            "docs": "/docs",
            "score": "POST /score",
            "metrics": "GET /metrics",
        }

    return app


def load_engine(model_path: Path, redis_url: str | None = None) -> FraudEngine:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}. Run `python -m fraud_engine.demo` first "
            "to train and save artifacts/model.joblib."
        )
    model = joblib.load(model_path)
    engine = FraudEngine(model, threshold=float(model.threshold))
    warmup_path = model_path.parent / "warmup.joblib"
    if warmup_path.exists():
        engine.warmup(joblib.load(warmup_path))
    return engine


def _lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return str(sock.getsockname()[0])
    except OSError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud detection scoring API + UI")
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "9101")))
    args = parser.parse_args()

    engine = load_engine(Path(args.model))
    app = create_app(engine)
    print(f"Fraud scoring API + UI on http://{args.host}:{args.port}/ui (threshold={engine.threshold:.4f})")
    if args.host in {"0.0.0.0", "::"}:
        lan = _lan_ip()
        if lan:
            print(f"LAN UI: http://{lan}:{args.port}/ui")
        print("WARNING: bound to all interfaces. Use only on a trusted local network;")
        print("add authentication before exposing this service beyond your LAN.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
