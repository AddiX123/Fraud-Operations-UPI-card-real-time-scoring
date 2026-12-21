"""Feature engineering with one causal feature engine used by both offline
training and online streaming, so training and serving see identical features.

The engine keeps per-entity state (velocity windows, historical amounts, geo
trajectories) and only ever looks at events that arrived *before* the current
transaction, which guarantees no look-ahead leakage.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd

FEATURES = [
    "hour",
    "dow",
    "is_night",
    "is_weekend",
    "is_round_amount",
    "amount",
    "log_amount",
    "amount_ratio_user",
    "amount_robust_z",
    "cnt_5m_user",
    "cnt_1h_user",
    "cnt_24h_user",
    "sum_amt_24h_user",
    "distinct_cards_24h_user",
    "distinct_merchants_24h_user",
    "gap_prev_user_s",
    "cnt_1h_card",
    "cnt_24h_card",
    "sum_amt_1h_card",
    "distinct_merchants_1h_card",
    "gap_prev_card_s",
    "device_cnt_24h",
    "device_age_hours",
    "new_device",
    "dist_home_km",
    "dist_prev_km",
    "gap_prev_geo_s",
    "implied_speed_kmh",
    "impossible_travel",
    "countries_24h",
    "country_change_24h",
    "beneficiary_cnt_24h",
    "is_new_beneficiary",
    "beneficiary_amount_ratio",
    "merchant_cnt_1h",
    "merchant_first_time_customer",
    "merchant_amount_ratio",
    "mcc_risk",
    "entry_mode_risk",
    "is_3ds",
    "auth_success",
    "is_card",
    "card_tenure_days",
]

EPS = 1e-6
WINDOWS = (300, 3600, 86400)
MAX_AMOUNTS = 300

_ENTRY_MODE_RISK = {"contactless": 0.10, "pos": 0.15, "ecom": 0.40, "keyed": 0.70}


def _to_epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    return pd.Timestamp(ts).timestamp()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def normalize_txn(txn: dict) -> dict:
    """Fill defaults so API callers do not have to send every field."""
    out = dict(txn)
    out.setdefault("channel", "CARD")
    out.setdefault("amount", 0.0)
    out.setdefault("currency", "INR")
    out.setdefault("merchant_id", "M-UNKNOWN")
    out.setdefault("mcc", "0000")
    out.setdefault("mcc_risk", 0.25)
    out.setdefault("country", "IN")
    out.setdefault("lat", 0.0)
    out.setdefault("lon", 0.0)
    out.setdefault("device_id", "DEV-UNKNOWN")
    out.setdefault("card_token", "")
    out.setdefault("card_brand", "")
    out.setdefault("card_country", "")
    out.setdefault("entry_mode", "ecom")
    out.setdefault("is_3ds", 0)
    out.setdefault("auth_success", 1)
    out.setdefault("beneficiary", "")
    out.setdefault("is_fraud", 0)
    out.setdefault("fraud_type", "")
    out["ts"] = _to_epoch(out["ts"])
    out["amount"] = float(out["amount"])
    out["is_3ds"] = int(bool(out["is_3ds"]))
    out["auth_success"] = int(bool(out["auth_success"]))
    out["channel"] = str(out["channel"]).upper()
    return out


class FeatureEngine:
    """Stateful, causal feature computation.

    Call :meth:`transform` exactly once per event in arrival order.  The
    returned dict contains every feature in :data:`FEATURES`.
    """

    def __init__(self, history_size: int = 2000, max_amounts: int = MAX_AMOUNTS):
        self.history_size = history_size
        self.max_amounts = max_amounts
        self.user_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=history_size))
        self.card_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=history_size))
        self.device_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=history_size))
        self.beneficiary_hist: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=history_size))
        self.merchant_hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.user_amounts: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_amounts))
        self.merchant_amounts: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_amounts))
        self.user_merchants: dict[str, set] = defaultdict(set)
        self.card_first_seen: dict[str, float] = {}
        self.device_first_seen: dict[str, float] = {}
        self.user_first_seen: dict[str, float] = {}
        self.user_home: dict[str, tuple[float, float]] = {}
        self.n_events = 0

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _window(dq: deque, ts: float, seconds: int):
        return [e for e in dq if ts - e[0] <= seconds]

    @staticmethod
    def _median(values, default: float = 0.0) -> float:
        return float(np.median(values)) if len(values) else default

    def _card_key(self, txn: dict) -> str:
        if txn["channel"] == "CARD" and txn.get("card_token"):
            return "C:" + str(txn["card_token"])
        return "U:" + str(txn["customer_id"])

    # ----------------------------------------------------------------- main
    def transform(self, txn: dict) -> dict:
        txn = normalize_txn(txn)
        ts = txn["ts"]
        cust = str(txn["customer_id"])
        amount = float(txn["amount"])
        channel = txn["channel"]
        is_card = 1 if channel == "CARD" else 0
        card_token = str(txn.get("card_token") or "")
        device_id = str(txn["device_id"])
        merchant_id = str(txn["merchant_id"])
        country = str(txn["country"])
        lat, lon = float(txn["lat"]), float(txn["lon"])
        beneficiary = str(txn.get("beneficiary") or "")

        # ---- amount vs. this customer's history (median / IQR) -------------
        past_amounts = list(self.user_amounts[cust])
        med = self._median(past_amounts, amount)
        if len(past_amounts) >= 4:
            q1, q3 = np.percentile(past_amounts, [25, 75])
            iqr = max(float(q3 - q1), 1.0)
        else:
            iqr = max(abs(med) * 0.5, 1.0)
        amount_ratio = amount / max(abs(med), 1.0)
        robust_z = (amount - med) / (iqr / 1.349 + EPS)

        # ---- user velocity / aggregates ------------------------------------
        u = self.user_hist[cust]
        u_5m = self._window(u, ts, 300)
        u_1h = self._window(u, ts, 3600)
        u_24h = self._window(u, ts, 86400)
        cnt_5m_user = len(u_5m)
        cnt_1h_user = len(u_1h)
        cnt_24h_user = len(u_24h)
        sum_amt_24h_user = float(sum(e[1] for e in u_24h))
        distinct_cards_24h_user = len({e[6] for e in u_24h})
        distinct_merchants_24h_user = len({e[2] for e in u_24h})
        gap_prev_user_s = ts - u[-1][0] if u else 7 * 86400.0

        # ---- card (or customer for UPI) velocity ---------------------------
        ckey = self._card_key(txn)
        c = self.card_hist[ckey]
        c_1h = self._window(c, ts, 3600)
        c_24h = self._window(c, ts, 86400)
        cnt_1h_card = len(c_1h)
        cnt_24h_card = len(c_24h)
        sum_amt_1h_card = float(sum(e[1] for e in c_1h))
        distinct_merchants_1h_card = len({e[2] for e in c_1h})
        gap_prev_card_s = ts - c[-1][0] if c else 7 * 86400.0

        # ---- device --------------------------------------------------------
        d = self.device_hist[device_id]
        device_cnt_24h = len(self._window(d, ts, 86400))
        device_first = self.device_first_seen.get(device_id)
        new_device = 0 if device_first is not None else 1
        device_age_hours = (ts - device_first) / 3600.0 if device_first is not None else 0.0

        # ---- geo: home, previous position, impossible travel ----------------
        if cust not in self.user_home:
            self.user_home[cust] = (lat, lon)
        home_lat, home_lon = self.user_home[cust]
        dist_home_km = haversine_km(lat, lon, home_lat, home_lon)

        prev = u[-1] if u else None
        if prev is None:
            dist_prev_km, gap_prev_geo_s, implied_speed_kmh = 0.0, 7 * 86400.0, 0.0
        else:
            dist_prev_km = haversine_km(lat, lon, prev[4], prev[5])
            gap_prev_geo_s = max(ts - prev[0], 1.0)
            implied_speed_kmh = dist_prev_km / (gap_prev_geo_s / 3600.0)
        impossible_travel = int(
            dist_prev_km > 500 and implied_speed_kmh > 900
        ) or int(dist_prev_km > 1000 and gap_prev_geo_s < 900)

        countries_24h = len({e[3] for e in u_24h})
        country_change_24h = int(countries_24h > 1)

        # ---- beneficiary (UPI payee) ----------------------------------------
        if channel == "UPI" and beneficiary:
            b = self.beneficiary_hist[(cust, beneficiary)]
            b_24h = self._window(b, ts, 86400)
            beneficiary_cnt_24h = len(b_24h)
            is_new_beneficiary = 0 if b else 1
            beneficiary_amount_ratio = amount / max(self._median([e[1] for e in b], amount), 1.0)
        else:
            beneficiary_cnt_24h = 0
            is_new_beneficiary = 0
            beneficiary_amount_ratio = 1.0

        # ---- merchant --------------------------------------------------------
        merchant_cnt_1h = len(self._window(self.merchant_hist[merchant_id], ts, 3600))
        merchant_first_time_customer = 0 if merchant_id in self.user_merchants[cust] else 1
        merchant_amount_ratio = amount / max(self._median(list(self.merchant_amounts[merchant_id]), amount), 1.0)

        # ---- time / channel --------------------------------------------------
        dt = pd.Timestamp(ts, unit="s", tz="UTC")
        hour = int(dt.hour)
        dow = int(dt.day_of_week)
        is_night = int(hour >= 22 or hour < 6)
        is_weekend = int(dow >= 5)
        is_round_amount = int(amount >= 100 and amount % 100 == 0)

        card_tenure_days = 0.0
        if is_card and card_token:
            first = self.card_first_seen.get(card_token)
            card_tenure_days = (ts - first) / 86400.0 if first is not None else 0.0
        else:
            first = self.user_first_seen.get(cust)
            card_tenure_days = (ts - first) / 86400.0 if first is not None else 0.0

        feats = {
            "hour": hour,
            "dow": dow,
            "is_night": is_night,
            "is_weekend": is_weekend,
            "is_round_amount": is_round_amount,
            "amount": amount,
            "log_amount": math.log1p(amount),
            "amount_ratio_user": amount_ratio,
            "amount_robust_z": robust_z,
            "cnt_5m_user": cnt_5m_user,
            "cnt_1h_user": cnt_1h_user,
            "cnt_24h_user": cnt_24h_user,
            "sum_amt_24h_user": sum_amt_24h_user,
            "distinct_cards_24h_user": distinct_cards_24h_user,
            "distinct_merchants_24h_user": distinct_merchants_24h_user,
            "gap_prev_user_s": gap_prev_user_s,
            "cnt_1h_card": cnt_1h_card,
            "cnt_24h_card": cnt_24h_card,
            "sum_amt_1h_card": sum_amt_1h_card,
            "distinct_merchants_1h_card": distinct_merchants_1h_card,
            "gap_prev_card_s": gap_prev_card_s,
            "device_cnt_24h": device_cnt_24h,
            "device_age_hours": device_age_hours,
            "new_device": new_device,
            "dist_home_km": dist_home_km,
            "dist_prev_km": dist_prev_km,
            "gap_prev_geo_s": gap_prev_geo_s,
            "implied_speed_kmh": implied_speed_kmh,
            "impossible_travel": impossible_travel,
            "countries_24h": countries_24h,
            "country_change_24h": country_change_24h,
            "beneficiary_cnt_24h": beneficiary_cnt_24h,
            "is_new_beneficiary": is_new_beneficiary,
            "beneficiary_amount_ratio": beneficiary_amount_ratio,
            "merchant_cnt_1h": merchant_cnt_1h,
            "merchant_first_time_customer": merchant_first_time_customer,
            "merchant_amount_ratio": merchant_amount_ratio,
            "mcc_risk": float(txn.get("mcc_risk", 0.25)),
            "entry_mode_risk": _ENTRY_MODE_RISK.get(str(txn.get("entry_mode", "ecom")), 0.40),
            "is_3ds": int(txn.get("is_3ds", 0)),
            "auth_success": int(txn.get("auth_success", 1)),
            "is_card": is_card,
            "card_tenure_days": card_tenure_days,
        }

        # ---- commit state (only after features are computed) ----------------
        rec = (ts, amount, merchant_id, country, lat, lon, ckey)
        self.user_hist[cust].append(rec)
        self.card_hist[ckey].append(rec)
        self.device_hist[device_id].append((ts, amount, country))
        self.user_amounts[cust].append(amount)
        self.merchant_amounts[merchant_id].append(amount)
        self.merchant_hist[merchant_id].append((ts, cust))
        self.user_merchants[cust].add(merchant_id)
        if channel == "UPI" and beneficiary:
            self.beneficiary_hist[(cust, beneficiary)].append((ts, amount))
        if is_card and card_token:
            self.card_first_seen.setdefault(card_token, ts)
        self.device_first_seen.setdefault(device_id, ts)
        self.user_first_seen.setdefault(cust, ts)
        self.n_events += 1
        return feats


def build_features(df: pd.DataFrame, engine: FeatureEngine | None = None) -> pd.DataFrame:
    """Replay a chronologically sorted frame through the causal engine."""
    engine = engine or FeatureEngine()
    records = df.reset_index(drop=True).to_dict("records")
    features = [engine.transform(r) for r in records]
    feat_df = pd.DataFrame(features, columns=FEATURES)
    base = df.reset_index(drop=True)
    # Drop raw columns that duplicate feature names (amount, is_3ds, ...).
    base = base.drop(columns=[c for c in FEATURES if c in base.columns], errors="ignore")
    return pd.concat([base, feat_df], axis=1)


def replay_features(df: pd.DataFrame, engine: FeatureEngine | None = None) -> FeatureEngine:
    """Advance a feature engine over a frame without returning features (warm-up)."""
    engine = engine or FeatureEngine()
    for rec in df.reset_index(drop=True).to_dict("records"):
        engine.transform(rec)
    return engine
