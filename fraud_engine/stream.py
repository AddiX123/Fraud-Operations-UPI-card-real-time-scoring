"""Redis Streams transport: producer + consumer group with explicit acks.

The consumer reads a batch, scores it in one model call (features are still
computed strictly in event order), writes alerts/predictions, and acks each
message only after success. Failed messages stay pending for retry or are
dropped after `max_attempts` so a poison event cannot block the group.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable

import redis

log = logging.getLogger(__name__)


class RedisStreamBus:
    def __init__(
        self,
        url: str = "redis://127.0.0.1:6399/0",
        stream: str = "fraud:events",
        max_len: int = 500_000,
    ):
        self.r = redis.Redis.from_url(url, decode_responses=True)
        self.stream = stream
        self.max_len = max_len

    def ensure_group(self, group: str, start: str = "0") -> None:
        try:
            self.r.xgroup_create(self.stream, group, id=start, mkstream=True)
        except redis.exceptions.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def publish(self, event: dict) -> str:
        return str(
            self.r.xadd(
                self.stream,
                {"payload": json.dumps(event, default=str)},
                maxlen=self.max_len,
                approximate=True,
            )
        )

    def publish_many(self, events: list[dict]) -> int:
        pipe = self.r.pipeline(transaction=False)
        for event in events:
            pipe.xadd(
                self.stream,
                {"payload": json.dumps(event, default=str)},
                maxlen=self.max_len,
                approximate=True,
            )
        pipe.execute()
        return len(events)

    def xinfo_groups(self) -> list[dict]:
        return self.r.xinfo_groups(self.stream)

    def pending_count(self, group: str) -> int:
        info = self.r.xpending(self.stream, group)
        if isinstance(info, dict):
            return int(info.get("count", 0) or 0)
        return int(len(info))


class FraudStreamConsumer:
    def __init__(
        self,
        engine,
        bus: RedisStreamBus,
        group: str,
        consumer: str,
        alert_stream: str = "fraud:alerts",
        alert_path: str | None = None,
        predictions_path: str | None = None,
        block_ms: int = 5000,
        batch: int = 200,
        max_attempts: int = 3,
    ):
        self.engine = engine
        self.bus = bus
        self.group = group
        self.consumer = consumer
        self.alert_stream = alert_stream
        self.alert_path = Path(alert_path) if alert_path else None
        if self.alert_path:
            self.alert_path.parent.mkdir(parents=True, exist_ok=True)
        self.predictions_path = Path(predictions_path) if predictions_path else None
        if self.predictions_path:
            self.predictions_path.parent.mkdir(parents=True, exist_ok=True)
        self.block_ms = block_ms
        self.batch = batch
        self.max_attempts = max_attempts
        self.attempts: dict[str, int] = {}
        self.processed = 0
        self.alerts = 0
        self.errors = 0

    # ------------------------------------------------------------------ output
    def _emit_alert(self, result: dict, label=None) -> None:
        payload = dict(result)
        if label is not None:
            # Demo ground truth for evaluation; production alerts never carry it.
            payload["label"] = int(label)
        encoded = json.dumps(payload, default=str)
        self.bus.r.xadd(self.alert_stream, {"payload": encoded})
        if self.alert_path:
            with self.alert_path.open("a", encoding="utf-8") as fh:
                fh.write(encoded + "\n")
        self.alerts += 1

    def _record_prediction(self, result: dict, event: dict) -> None:
        if not self.predictions_path:
            return
        rec = {
            "txn_id": result.get("txn_id"),
            "alert": bool(result.get("alert")),
            "probability": result.get("probability"),
            "risk_score": result.get("risk_score"),
            "threshold": result.get("threshold"),
            "latency_ms": result.get("latency_ms"),
            "queue_ms": result.get("queue_ms"),
            "batch_ms": result.get("batch_ms"),
            "reason_codes": [r.get("code") for r in result.get("reason_codes", [])],
            # Demo-only ground truth; production payloads never carry a label.
            "label": event.get("is_fraud"),
        }
        with self.predictions_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    # ------------------------------------------------------------------ process
    def run_once(self) -> int:
        """Read, score in a batch, persist/ack. Returns messages handled."""
        try:
            resp = self.bus.r.xreadgroup(
                self.group, self.consumer, {self.bus.stream: ">"}, count=self.batch, block=self.block_ms
            )
        except redis.exceptions.ResponseError as exc:
            if "NOGROUP" not in str(exc):
                raise
            # Stream/key was recreated (or the group was dropped); recreate it
            # and retry once instead of killing the consumer loop.
            log.warning("Consumer group missing, recreating %s on %s", self.group, self.bus.stream)
            self.bus.ensure_group(self.group)
            resp = self.bus.r.xreadgroup(
                self.group, self.consumer, {self.bus.stream: ">"}, count=self.batch, block=self.block_ms
            )
        if not resp:
            return 0
        messages = [(msg_id, fields) for _stream, entries in resp for msg_id, fields in entries]

        events: list[tuple[str, dict]] = []
        for msg_id, fields in messages:
            try:
                events.append((msg_id, json.loads(fields["payload"])))
            except Exception:
                log.exception("Malformed payload %s; acking and dropping", msg_id)
                self.bus.r.xack(self.bus.stream, self.group, msg_id)
        if not events:
            return 0

        txns = [event for _msg_id, event in events]
        t0 = time.perf_counter()
        try:
            results = self.engine.score_batch(txns)
        except Exception:
            log.exception("Batch scoring failed; falling back to per-message scoring")
            results = []
            for txn in txns:
                try:
                    results.append(self.engine.score(txn))
                except Exception:
                    self.errors += 1
                    log.exception("Scoring failed for %s", txn.get("txn_id"))
                    results.append(None)
        scored_s = time.perf_counter() - t0

        done = 0
        for (msg_id, event), result in zip(events, results):
            if result is None:
                self.attempts[msg_id] = self.attempts.get(msg_id, 0) + 1
                if self.attempts[msg_id] >= self.max_attempts:
                    log.error("Dropping poison message %s after %d attempts", msg_id, self.max_attempts)
                    self.bus.r.xack(self.bus.stream, self.group, msg_id)
                continue
            result["queue_ms"] = max(0.0, time.perf_counter() * 1000.0 - int(msg_id.split("-")[0]))
            result["consumer_batch_ms"] = scored_s * 1000.0
            self._record_prediction(result, event)
            if result.get("alert"):
                self._emit_alert(result, event.get("is_fraud"))
            self.bus.r.xack(self.bus.stream, self.group, msg_id)
            self.processed += 1
            done += 1
        return done

    def run_forever(self, stop: threading.Event, on_batch: Callable[[int], None] | None = None) -> None:
        log.info("Consumer %s listening on %s (group %s)", self.consumer, self.bus.stream, self.group)
        while not stop.is_set():
            processed = self.run_once()
            if on_batch is not None:
                on_batch(processed)

    def pending(self) -> dict:
        return {"pending": self.bus.pending_count(self.group)}
