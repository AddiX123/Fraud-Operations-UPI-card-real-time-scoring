"""Terminal console for the fraud engine.

The TUI is a local demo/replay console: it loads the deployed model, builds a
feature stream (synthetic or a JSONL export), and shows a live table plus the
latest transaction's risk, reason codes, and SHAP contributions. When an alert
fires it opens a full-screen alarm modal and asks for a local verification PIN.

The PIN is an in-memory app PIN. A terminal/web app cannot read or use the
operating system's lock-screen password; this prompt deliberately does not ask
for it.
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from rich.panel import Panel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Header, Input, Static

from .config import DataConfig
from .engine import FraudEngine
from .synthetic import COLUMNS, generate_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts/model.joblib"
WARMUP_PATH = ROOT / "artifacts/warmup.joblib"


def _valid_pin(pin: str | None) -> bool:
    return bool(pin) and 4 <= len(pin) <= 16 and all(ch.isprintable() for ch in pin)


def _row_to_txn(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in COLUMNS:
        value = row.get(key, "")
        if key == "ts":
            if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
                out[key] = float(value)
            else:
                try:
                    out[key] = float(pd.Timestamp(value).timestamp())
                except Exception:
                    out[key] = time.time()
            continue
        if isinstance(value, np.integer):
            out[key] = int(value)
        elif isinstance(value, np.floating):
            out[key] = float(value)
        elif isinstance(value, np.bool_):
            out[key] = bool(value)
        elif value is None:
            out[key] = ""
        elif isinstance(value, float) and math.isnan(value):
            out[key] = ""
        else:
            try:
                if pd.isna(value):
                    out[key] = ""
                    continue
            except (TypeError, ValueError):
                pass
            out[key] = value
    return out


def _engine_with_warmup(warmup_df: pd.DataFrame | None) -> FraudEngine:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Run `make demo` or "
            "`python -m fraud_engine.demo` first."
        )
    model = joblib.load(MODEL_PATH)
    engine = FraudEngine(model, threshold=float(model.threshold))
    if warmup_df is not None and len(warmup_df):
        engine.warmup(warmup_df)
    return engine


def _demo_feed(rows: int, seed: int) -> tuple[FraudEngine, list[dict[str, Any]]]:
    df = generate_dataset(
        DataConfig(
            n_transactions=max(rows, 100),
            fraud_rate=0.01,
            n_customers=max(200, rows // 5),
            days=max(10, rows // 100),
            seed=seed,
        )
    )
    df = df.sort_values("ts").reset_index(drop=True)
    warmup_n = max(50, min(len(df) // 10, 300))
    engine = _engine_with_warmup(df.iloc[:warmup_n])
    events = [_row_to_txn(row) for row in df.iloc[warmup_n:].to_dict("records")]
    return engine, events


def _file_feed(path: Path) -> tuple[FraudEngine, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"No JSONL transactions found in {path}")
    warmup = joblib.load(WARMUP_PATH) if WARMUP_PATH.exists() else None
    engine = _engine_with_warmup(warmup)
    return engine, records


def _fmt_ts(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
            "%d %b %Y %H:%M:%S UTC"
        )
    except Exception:
        return str(ts)


def _money(amount: Any) -> str:
    try:
        return f"₹{float(amount):,.2f}"
    except Exception:
        return str(amount)


def _risk_bar(risk: float) -> str:
    filled = max(0, min(20, int(round(float(risk) * 20))))
    return "[" + "█" * filled + "░" * (20 - filled) + "]"


class AlertScreen(ModalScreen[bool]):
    """Full-screen alarm with a local PIN gate."""

    BINDINGS = [("escape", "dismiss_alert", "Dismiss")]

    CSS = """
    AlertScreen { align: center middle; background: #0b0f14; }
    #dialog {
        width: 100; max-width: 95%; height: auto; max-height: 90%;
        background: #111820; border: round #ff5555; padding: 1 2;
    }
    #alarm { text-align: center; text-style: bold; color: #ff5555; }
    #alert-sub { text-align: center; color: #e6e6e6; margin-top: 1; }
    #alert-reasons { color: #d7e0e8; margin-top: 1; }
    #alert-note { color: #8b98a5; margin-top: 1; }
    #pin-input { margin-top: 1; }
    #btn-row { align-horizontal: right; height: auto; margin-top: 1; }
    #pin-msg { color: #ffaa55; margin-top: 1; }
    """

    def __init__(
        self,
        result: dict[str, Any],
        txn: dict[str, Any],
        pin: str | None,
        pin_set: bool,
    ) -> None:
        super().__init__()
        self.result = result
        self.txn = txn
        self.pin = pin
        self.pin_set = pin_set
        self.attempts = 0
        self._blink_on = True

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("ALARM", id="alarm")
            yield Static(self._subtitle(), id="alert-sub")
            yield Static(self._reasons(), id="alert-reasons")
            yield Static(
                "Local verification PIN — this is not the OS lock-screen password.",
                id="alert-note",
            )
            yield Input(
                password=True,
                placeholder=(
                    "Set a 4–16 character local PIN"
                    if not self.pin_set
                    else "Enter local PIN"
                ),
                id="pin-input",
            )
            with Horizontal(id="btn-row"):
                yield Button("Verify", id="verify-btn", variant="primary")
                yield Button("Dismiss", id="dismiss-btn")
            yield Static("", id="pin-msg")

    def on_mount(self) -> None:
        self.app.bell()
        self.query_one("#pin-input", Input).focus()
        self.set_interval(0.9, self._blink)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "pin-input":
            self._verify()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "verify-btn":
            self._verify()
        elif event.button.id == "dismiss-btn":
            self.dismiss(False)

    def action_dismiss_alert(self) -> None:
        self.dismiss(False)

    def _verify(self) -> None:
        pin = self.query_one("#pin-input", Input).value.strip()
        message = self.query_one("#pin-msg", Static)
        if not self.pin_set:
            if not _valid_pin(pin):
                message.update("Use 4–16 printable characters for the local PIN.")
                return
            self.app.set_pin(pin)
            self.dismiss(True)
            return
        if hmac.compare_digest(pin, self.app.pin or ""):
            self.dismiss(True)
            return
        self.attempts += 1
        if self.attempts >= 3:
            message.update("Locked — dismiss this alarm and wait for the next one.")
            self.query_one("#verify-btn", Button).disabled = True
        else:
            self.query_one("#pin-input", Input).value = ""
            message.update(f"Incorrect PIN ({self.attempts}/3).")

    def _blink(self) -> None:
        try:
            self.query_one("#alarm", Static).update("ALARM!" if self._blink_on else "ALARM")
            self._blink_on = not self._blink_on
        except Exception:
            pass

    def _subtitle(self) -> str:
        result = self.result
        return (
            f"{result.get('txn_id')} • {result.get('channel')} • "
            f"{_money(result.get('amount'))} • risk {float(result.get('risk_score', 0)):.4f}"
        )

    def _reasons(self) -> str:
        lines = [
            f"{r.get('code')} — {r.get('title')} "
            f"({float(r.get('contribution', 0)):+.3f})"
            for r in self.result.get("reason_codes", [])
        ]
        if not lines:
            return "No material reason codes."
        lines.append("")
        for r in self.result.get("reason_codes", []):
            lines.append(str(r.get("detail", "")))
        return "\n".join(lines)


class HelpScreen(ModalScreen[None]):
    BINDINGS = [("escape", "close", "Close"), ("q", "close", "Close")]

    CSS = """
    HelpScreen { align: center middle; background: #0b0f14; }
    #dialog {
        width: 100; max-width: 95%; height: auto; max-height: 90%;
        background: #111820; border: round #7fe7c9; padding: 1 2;
    }
    #help-text { color: #d7e0e8; }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("HELP", id="alarm")
            yield Static(
                "Commands: help, pause, resume, rescan, pin, alert, clear, quit.\n\n"
                "The TUI runs a synthetic demo feed by default. Use --file events.jsonl "
                "to replay a JSONL transaction export. The alarm asks for a local PIN; "
                "this app cannot read or use your device's lock-screen password.\n\n"
                "The web UI is separate: `make api` binds 0.0.0.0:9101 for other "
                "devices on the local network.",
                id="help-text",
            )
            yield Button("Close", id="close-btn", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#close-btn", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "close-btn":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)


class PinScreen(ModalScreen[bool]):
    BINDINGS = [("escape", "cancel", "Cancel")]

    CSS = """
    PinScreen { align: center middle; background: #0b0f14; }
    #dialog {
        width: 80; max-width: 95%; height: auto; max-height: 90%;
        background: #111820; border: round #7fe7c9; padding: 1 2;
    }
    #pin-text { color: #d7e0e8; margin-bottom: 1; }
    """

    def __init__(self, pin: str | None, pin_set: bool) -> None:
        super().__init__()
        self.pin = pin
        self.pin_set = pin_set

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("LOCAL VERIFICATION PIN", id="alarm")
            yield Static(
                "Set a 4–16 character PIN used by this terminal session. "
                "It is not the OS lock-screen password.",
                id="pin-text",
            )
            yield Input(
                password=True,
                placeholder="New local PIN" if not self.pin_set else "New local PIN",
                id="pin-input",
            )
            with Horizontal(id="btn-row"):
                yield Button("Save", id="save-btn", variant="primary")
                yield Button("Cancel", id="cancel-btn")
            yield Static("", id="pin-msg")

    def on_mount(self) -> None:
        self.query_one("#pin-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "pin-input":
            self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save-btn":
            self._save()
        elif event.button.id == "cancel-btn":
            self.dismiss(False)

    def action_cancel(self) -> None:
        self.dismiss(False)

    def _save(self) -> None:
        pin = self.query_one("#pin-input", Input).value.strip()
        if not _valid_pin(pin):
            self.query_one("#pin-msg", Static).update("Use 4–16 printable characters.")
            return
        self.app.set_pin(pin)
        self.dismiss(True)


class FraudApp(App):
    TITLE = "Fraud Ops Local Console"
    SUB_TITLE = "local terminal console"

    CSS = """
    Screen { background: #0b0f14; color: #d7e0e8; }
    Header { background: #0f1720; color: #7fe7c9; }
    Footer { background: #0f1720; color: #8b98a5; }
    #title { padding: 0 1; text-style: bold; color: #7fe7c9; }
    #status { padding: 0 1; color: #8b98a5; }
    #stats { padding: 0 1 1 1; color: #c9d4dc; }
    #main { height: 1fr; }
    #table-pane {
        width: 3fr; border: round #263241; margin: 0 1 0 1; padding: 0 1;
    }
    #detail-pane {
        width: 2fr; border: round #263241; margin: 0 1 1 0; padding: 0 1;
    }
    .pane-title { text-style: bold; color: #7fe7c9; padding: 0 0 1 0; }
    DataTable { background: #0b0f14; }
    DataTable > .datatable--header { background: #111a22; color: #7fe7c9; }
    #detail-scroll { height: 1fr; }
    #cmd { margin: 0 1 1 1; }
    """

    def __init__(
        self,
        source: str,
        rows: int = 1500,
        rate: float = 0.06,
        seed: int = 7,
        file_path: Path | None = None,
        pin: str | None = None,
    ) -> None:
        super().__init__()
        self.source = source
        self.rows = rows
        self.rate = max(0.0, rate)
        self.seed = seed
        self.file_path = file_path
        self.pin = pin or os.environ.get("FRAUD_TUI_PIN") or None
        self.pin_set = _valid_pin(self.pin)
        if not self.pin_set:
            self.pin = None

        self.queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.paused = False
        self.scored = 0
        self.alerts = 0
        self.total = 0
        self.results: deque[tuple[dict[str, Any], dict[str, Any]]] = deque(maxlen=200)
        self.pending_alerts: deque[tuple[dict[str, Any], dict[str, Any]]] = deque()
        self.alert_screen: AlertScreen | None = None
        self.error: str | None = None
        self.ready = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("FRAUD OPS // LOCAL CONSOLE", id="title")
        yield Static(self._status_text(), id="status")
        yield Static(self._stats_text(), id="stats")
        with Horizontal(id="main"):
            with Vertical(id="table-pane"):
                yield Static("LIVE FEED", classes="pane-title")
                yield DataTable(id="txns", cursor_type="row")
            with Vertical(id="detail-pane"):
                yield Static("DETAIL", classes="pane-title")
                with VerticalScroll(id="detail-scroll"):
                    yield Static("Waiting for the first transaction...", id="detail")
        yield Input(
            placeholder="help | pause | resume | rescan | pin | alert | clear | quit",
            id="cmd",
        )
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#txns", DataTable)
        table.add_column("Time", key="time")
        table.add_column("Channel", key="channel")
        table.add_column("Amount", key="amount")
        table.add_column("Risk", key="risk")
        table.add_column("Status", key="status")
        table.add_column("Reason", key="reason")
        self.set_interval(0.2, self._drain)
        self.query_one("#cmd", Input).focus()
        self._start_feed()

    # ------------------------------------------------------------------ feed
    def _start_feed(self) -> None:
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._feed_loop, args=(self.stop_event,), daemon=True
        )
        self.thread.start()

    def _stop_feed(self) -> None:
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)

    def _feed_loop(self, stop_event: threading.Event) -> None:
        try:
            if self.source == "file":
                assert self.file_path is not None
                engine, events = _file_feed(self.file_path)
                label = f"JSONL FEED • {self.file_path.name}"
            else:
                engine, events = _demo_feed(self.rows, self.seed)
                label = f"DEMO FEED • {self.rows} rows"
            self.total = len(events)
            self.queue.put(("ready", label))
            for txn in events:
                if stop_event.is_set():
                    break
                while self.paused and not stop_event.is_set():
                    time.sleep(0.1)
                if stop_event.is_set():
                    break
                try:
                    result = engine.score(txn, commit=True)
                except Exception as exc:
                    self.queue.put(("error", str(exc)))
                    continue
                self.queue.put(("result", result, txn))
                if self.rate:
                    time.sleep(self.rate)
            self.queue.put(("done", None))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def _drain(self) -> None:
        while True:
            try:
                message = self.queue.get_nowait()
            except queue.Empty:
                break
            kind = message[0]
            if kind == "ready":
                self.ready = True
                self._set_status(f"{message[1]} • loading model complete")
                self._update_stats()
            elif kind == "result":
                result, txn = message[1], message[2]
                self.scored += 1
                self.results.append((result, txn))
                self._add_row(result, txn)
                self._update_detail(result, txn)
                self._update_stats()
                if result.get("alert"):
                    self.alerts += 1
                    if self.alert_screen is None:
                        self._open_alert(result, txn)
                    else:
                        self.pending_alerts.append((result, txn))
            elif kind == "error":
                self.error = message[1]
                self._set_status(f"ERROR: {self.error}")
                self._stop_feed()
            elif kind == "done":
                if self.paused:
                    self._set_status("Paused — feed finished while paused")
                else:
                    self._set_status("Feed complete — type rescan to run again")
                self._update_stats()

    # ------------------------------------------------------------------ ui
    def _open_alert(self, result: dict[str, Any], txn: dict[str, Any]) -> None:
        self.alert_screen = AlertScreen(result, txn, self.pin, self.pin_set)
        self.push_screen(self.alert_screen, self._alert_closed)

    def _alert_closed(self, _result: bool | None) -> None:
        self.alert_screen = None
        if self.pending_alerts:
            result, txn = self.pending_alerts.popleft()
            self._open_alert(result, txn)

    def _add_row(self, result: dict[str, Any], txn: dict[str, Any]) -> None:
        table = self.query_one("#txns", DataTable)
        alert = bool(result.get("alert"))
        reason = result["reason_codes"][0]["code"] if result.get("reason_codes") else "—"
        table.add_row(
            Text(_fmt_ts(result.get("ts")), style="dim"),
            str(result.get("channel", "")),
            Text(_money(result.get("amount")), justify="right"),
            Text(
                f"{float(result.get('risk_score', 0)):.4f}",
                style="bold red" if alert else "",
            ),
            Text("ALERT" if alert else "clear", style="bold red" if alert else "green"),
            reason,
            key=f"row-{self.scored}",
        )

    def _update_detail(self, result: dict[str, Any], txn: dict[str, Any]) -> None:
        alert = bool(result.get("alert"))
        lines = Text()
        lines.append(f"{result.get('txn_id')}  ", style="bold")
        lines.append(f"{result.get('channel', '')}  ", style="cyan")
        lines.append(f"{_money(result.get('amount'))}\n")
        lines.append(f"{_fmt_ts(result.get('ts'))}\n\n")
        lines.append(
            f"Risk {float(result.get('risk_score', 0)):.4f} / "
            f"threshold {float(result.get('threshold', 0)):.4f}  ",
            style="bold",
        )
        lines.append("ALERT\n" if alert else "CLEAR\n", style="bold red" if alert else "bold green")
        lines.append(_risk_bar(float(result.get("risk_score", 0))) + "\n")
        lines.append(
            f"Probability {float(result.get('probability', 0)):.4f} • "
            f"supervised {float(result.get('supervised_prob', 0)):.4f} • "
            f"isolation {float(result.get('isolation_score', 0)):.4f}\n"
        )
        if alert:
            lines.append("\nReason codes:\n", style="bold")
            for reason in result.get("reason_codes", [])[:5]:
                lines.append(
                    f"  {reason.get('code')} — {reason.get('title')} "
                    f"({float(reason.get('contribution', 0)):+.3f})\n"
                )
                lines.append(f"    {reason.get('detail', '')}\n", style="dim")
        else:
            lines.append("\nNo material reason codes (clear).\n")
        contributions = result.get("contributions", [])
        if contributions:
            lines.append("\nTop SHAP contributions:\n", style="bold")
            for item in contributions[:5]:
                lines.append(
                    f"  {item.get('label', item.get('feature', ''))}: "
                    f"{float(item.get('shap_value', 0)):+.3f} "
                    f"(value={item.get('value')})\n"
                )
        lines.append(
            f"\nLatency {float(result.get('latency_ms', 0)):.1f} ms • "
            f"batch {float(result.get('batch_ms', 0)):.1f} ms\n"
        )
        if "is_fraud" in txn:
            label = "fraud" if int(txn["is_fraud"]) else "legit"
            lines.append(f"Demo label: {label} (revealed after scoring)\n", style="dim")
        self.query_one("#detail", Static).update(
            Panel(
                lines,
                title="Latest transaction",
                border_style="red" if alert else "green",
            )
        )

    def _status_text(self) -> str:
        if self.error:
            return f"ERROR: {self.error}"
        if self.thread and self.thread.is_alive() and not self.ready:
            return "Loading model / preparing feed..."
        if self.thread and not self.thread.is_alive():
            return "Feed complete — type rescan to run again"
        source = "JSONL" if self.source == "file" else "DEMO"
        return (
            f"{source} FEED • {self.total} events • "
            f"{self.rate * 1000:.0f} ms/event • model threshold loaded"
        )

    def _stats_text(self) -> Text:
        if self.thread and self.thread.is_alive() and not self.ready:
            state = "LOADING"
        elif self.paused:
            state = "PAUSED"
        elif self.thread and self.thread.is_alive():
            state = "RUNNING"
        else:
            state = "IDLE"
        pin = "PIN set" if self.pin_set else "PIN not set"
        return Text.assemble(
            ("Scored ", "dim"), (str(self.scored), "bold"),
            ("  •  Alerts ", "dim"), (str(self.alerts), "bold red"),
            ("  •  Pending ", "dim"), (str(len(self.pending_alerts)), "bold"),
            ("  •  ", "dim"), (state, "cyan"),
            ("  •  ", "dim"), (pin, "yellow"),
        )

    def _set_status(self, value: str) -> None:
        self.query_one("#status", Static).update(value)

    def _update_stats(self) -> None:
        self.query_one("#stats", Static).update(self._stats_text())

    def set_pin(self, pin: str) -> None:
        if _valid_pin(pin):
            self.pin = pin
            self.pin_set = True

    # ---------------------------------------------------------------- input
    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "cmd":
            return
        raw = event.value.strip()
        event.input.value = ""
        command = raw.lower()
        if command in {"quit", "q", "exit"}:
            self.exit()
        elif command == "help":
            self.push_screen(HelpScreen())
        elif command == "pause":
            self.paused = True
            self._set_status("Paused — type resume to continue")
            self._update_stats()
        elif command == "resume":
            self.paused = False
            self._set_status("Resumed")
            self._update_stats()
        elif command == "rescan":
            self._rescan()
        elif command == "pin":
            self.push_screen(PinScreen(self.pin, self.pin_set))
        elif command == "alert":
            if self.results and self.results[-1][0].get("alert"):
                self._open_alert(*self.results[-1])
            else:
                self._set_status("No alert in the latest result")
        elif command == "clear":
            self.query_one("#txns", DataTable).clear()
            self.results.clear()
            self.scored = 0
            self.alerts = 0
            self.pending_alerts.clear()
            if self.alert_screen is not None:
                self.alert_screen.dismiss(False)
            self.alert_screen = None
            self._set_status("Console cleared")
        else:
            self._set_status(f"Unknown command: {raw} — type help")

    def _rescan(self) -> None:
        self._stop_feed()
        self.query_one("#txns", DataTable).clear()
        self.results.clear()
        self.scored = 0
        self.alerts = 0
        self.pending_alerts.clear()
        if self.alert_screen is not None:
            self.alert_screen.dismiss(False)
        self.alert_screen = None
        self.error = None
        self._start_feed()
        self._set_status("Rescan started...")
        self._update_stats()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fraud engine local terminal console")
    parser.add_argument("--file", type=Path, help="replay a JSONL transaction export")
    parser.add_argument("--rows", type=int, default=1500, help="synthetic demo rows (default: 1500)")
    parser.add_argument("--rate", type=float, default=0.06, help="seconds between events (default: 0.06)")
    parser.add_argument("--seed", type=int, default=7, help="synthetic demo seed")
    parser.add_argument("--pin", help="local verification PIN (prefer FRAUD_TUI_PIN)")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not MODEL_PATH.exists():
        print(
            f"Model artifact not found: {MODEL_PATH}\n"
            "Run `make demo` or `python -m fraud_engine.demo` first."
        )
        return 1
    if args.pin and not _valid_pin(args.pin):
        print("Local PIN must be 4–16 printable characters.")
        return 2
    app = FraudApp(
        source="file" if args.file else "demo",
        rows=max(args.rows, 100),
        rate=args.rate,
        seed=args.seed,
        file_path=args.file,
        pin=args.pin,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
