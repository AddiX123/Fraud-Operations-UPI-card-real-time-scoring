"""Synthetic UPI / card transaction data with realistic fraud patterns.

The generator is reproducible (same seed -> same dataset) and injects fraud as
*clustered sequences* (card testing, account takeover, amount spikes, velocity
bursts, impossible travel, subtle fraud) so velocity and geo features have
something realistic to learn from. A small number of legitimate transactions
are deliberately risky (travelers, business velocity) to keep false positives
realistic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from .config import DataConfig

COUNTRIES = {
    "IN": (20.5937, 78.9629, 0.55),
    "US": (39.8283, -98.5795, 0.15),
    "GB": (55.3781, -3.4360, 0.10),
    "AE": (23.4241, 53.8478, 0.10),
    "SG": (1.3521, 103.8198, 0.07),
    "CA": (56.1304, -106.3468, 0.03),
}

MCC_RISK = {
    "3900": 0.65,  # non-financial
    "4829": 0.55,  # misc services
    "5799": 0.45,  # misc retail
    "7995": 0.70,  # gaming
    "9171": 0.60,  # lottery
    "5732": 0.30,  # electronics
    "4722": 0.35,  # travel
    "5812": 0.25,  # restaurants
    "5411": 0.15,  # grocery
    "5814": 0.20,  # eatable
}
DEFAULT_MCC_RISK = 0.25
MERCHANT_MCCS = [
    "5814", "5411", "5732", "4722", "5812", "5799", "4829",
    "7995", "9171", "5814", "5411", "5732",
]

HOUR_WEIGHT = np.array(
    [0.35, 0.30, 0.35, 0.60, 1.10, 2.00, 3.20, 4.20, 4.00, 3.20, 2.80, 3.00,
     3.60, 4.00, 4.40, 4.60, 4.20, 3.80, 3.20, 3.60, 4.40, 4.80, 3.60, 2.20]
)

COLUMNS = [
    "txn_id", "ts", "channel", "customer_id", "amount", "currency", "merchant_id",
    "mcc", "mcc_risk", "country", "lat", "lon", "device_id", "card_token",
    "card_brand", "card_country", "entry_mode", "is_3ds", "auth_success",
    "beneficiary", "is_fraud", "fraud_type",
]


@dataclass
class Customer:
    customer_id: str
    home_lat: float
    home_lon: float
    country: str
    amount_median: float
    amount_sigma: float
    devices: list
    cards: list
    upi_ids: list


def _jitter(rng, lat, lon, km):
    return (
        lat + rng.normal(0, km / 111.0),
        lon + rng.normal(0, km / (111.0 * max(math.cos(math.radians(lat)), 0.2))),
    )


def _geo(rng, cust, travel_prob=0.045):
    if rng.random() < travel_prob:
        others = [c for c in COUNTRIES if c != cust.country]
        country = str(rng.choice(others))
        lat0, lon0, _ = COUNTRIES[country]
        return country, lat0 + rng.normal(0, 6), lon0 + rng.normal(0, 8)
    lat, lon = _jitter(rng, cust.home_lat, cust.home_lon, float(rng.choice([0.5, 1.5, 4, 10])))
    return cust.country, lat, lon


def _foreign_geo(rng, cust):
    others = [c for c in COUNTRIES if c != cust.country]
    country = str(rng.choice(others))
    lat0, lon0, _ = COUNTRIES[country]
    return country, lat0 + rng.normal(0, 5), lon0 + rng.normal(0, 7)


def _make_customers(rng, n):
    customers = []
    for i in range(n):
        country = str(rng.choice(list(COUNTRIES), p=[c[2] for c in COUNTRIES.values()]))
        lat0, lon0, _ = COUNTRIES[country]
        lat = lat0 + rng.normal(0, 8)
        lon = lon0 + rng.normal(0, 10)
        n_dev = int(rng.integers(1, 4))
        devices = [f"DEV-{i:05d}-{j}" for j in range(n_dev)]
        cards = []
        for _ in range(1 if rng.random() < 0.55 else 2):
            cards.append(
                {
                    "token": f"CARD-{rng.integers(1_000_000, 9_999_999)}",
                    "brand": str(rng.choice(["visa", "mastercard", "amex"], p=[0.55, 0.35, 0.10])),
                    "country": country if rng.random() < 0.90 else str(rng.choice([c for c in COUNTRIES if c != country])),
                    "age_days": int(rng.integers(5, 1500)),
                    "entry_mode": str(rng.choice(["contactless", "ecom", "pos", "keyed"], p=[0.45, 0.35, 0.15, 0.05])),
                }
            )
        n_upi = int(rng.integers(1, 3))
        upi_ids = [f"user{i:05d}@bank{int(rng.integers(0, 4))}" for _ in range(n_upi)]
        median = float(np.exp(rng.normal(math.log(900), 0.55)))
        median *= float(rng.choice([0.7, 1.0, 1.6, 3.0], p=[0.15, 0.60, 0.18, 0.07]))
        customers.append(
            Customer(
                customer_id=f"CUST-{i:06d}",
                home_lat=float(lat),
                home_lon=float(lon),
                country=country,
                amount_median=median,
                amount_sigma=float(rng.uniform(0.5, 1.1)),
                devices=devices,
                cards=cards,
                upi_ids=upi_ids,
            )
        )
    return customers


def _make_merchants(rng, n=180):
    merchants = []
    for i in range(n):
        mcc = str(rng.choice(MERCHANT_MCCS))
        merchants.append({"merchant_id": f"M-{i:04d}", "mcc": mcc, "risk": MCC_RISK.get(mcc, DEFAULT_MCC_RISK)})
    return merchants


def _txn(
    rng,
    cust: Customer,
    ts,
    *,
    channel,
    amount,
    merchants,
    payees,
    country,
    lat,
    lon,
    device_id,
    card=None,
    beneficiary=None,
    entry_mode=None,
    is_3ds=None,
    auth_success=None,
    is_fraud=0,
    fraud_type="",
):
    merchant = merchants[int(rng.integers(len(merchants)))]
    if channel == "CARD":
        card = card or cust.cards[0]
        entry_mode = entry_mode or card["entry_mode"]
        is_3ds = rng.random() < 0.60 if is_3ds is None else bool(is_3ds)
        auth_success = rng.random() < 0.95 if auth_success is None else bool(auth_success)
        extras = {
            "card_token": card["token"],
            "card_brand": card["brand"],
            "card_country": card["country"],
            "entry_mode": entry_mode,
            "is_3ds": int(bool(is_3ds)),
            "auth_success": int(bool(auth_success)),
            "beneficiary": "",
        }
    else:
        beneficiary = beneficiary or payees[int(rng.integers(len(payees)))]
        if entry_mode is None:
            # Deterministic per transaction, without perturbing the main RNG
            # stream (which drives amounts, timing and fraud placement).
            key = f"{cust.customer_id}|{float(amount)}|{pd.Timestamp(ts).timestamp()}"
            entry_mode = ["qr", "app", "pin"][sum(key.encode()) % 3]
        extras = {
            "card_token": "",
            "card_brand": "",
            "card_country": "",
            "entry_mode": entry_mode,
            "is_3ds": 0,
            "auth_success": 1 if auth_success is None else int(bool(auth_success)),
            "beneficiary": beneficiary,
        }
    return {
        "ts": pd.Timestamp(ts),
        "channel": channel,
        "customer_id": cust.customer_id,
        "amount": round(float(amount), 2),
        "currency": "INR",
        "merchant_id": merchant["merchant_id"],
        "mcc": merchant["mcc"],
        "mcc_risk": merchant["risk"],
        "country": country,
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        "device_id": device_id,
        **extras,
        "is_fraud": int(is_fraud),
        "fraud_type": fraud_type,
    }


def _legit_txn(rng, cust, ts, merchants, payees):
    channel = "CARD" if rng.random() < 0.62 else "UPI"
    amount = cust.amount_median * math.exp(rng.normal(0, cust.amount_sigma))
    if rng.random() < 0.08:
        amount = float(round(amount / 100.0) * 100)
    amount = max(1.0, amount)
    country, lat, lon = _geo(rng, cust, travel_prob=0.045)
    device = cust.devices[0] if rng.random() < 0.92 else rng.choice(cust.devices)
    if rng.random() < 0.012:
        device = f"DEV-NEW-{rng.integers(1_000_000, 9_999_999)}"
    if channel == "CARD":
        card = cust.cards[0] if rng.random() < 0.85 else rng.choice(cust.cards)
        return _txn(rng, cust, ts, channel="CARD", amount=amount, merchants=merchants,
                    payees=payees, country=country, lat=lat, lon=lon, device_id=device, card=card)
    beneficiary = payees[int(rng.integers(len(payees)))]
    return _txn(rng, cust, ts, channel="UPI", amount=amount, merchants=merchants, payees=payees,
                country=country, lat=lat, lon=lon, device_id=device, beneficiary=beneficiary)


def _pattern_rows(rng, cust, t0, pattern, merchants, payees, channel=None):
    if channel is None:
        # Fraud runs on both rails (~40% UPI / ~60% card) so the model cannot
        # use channel as a proxy for the label.
        channel = "UPI" if rng.random() < 0.40 else "CARD"
    is_card = channel == "CARD"
    rows = []
    if pattern == "card_testing":
        card = cust.cards[0] if is_card else None
        n = int(rng.integers(8, 16))
        for i in range(n):
            ts = t0 + timedelta(seconds=float(i * rng.uniform(25, 90)))
            amount = float(rng.choice([50, 100, 150, 200, 350, 500, 700, 999]))
            rows.append(_txn(rng, cust, ts, channel=channel, amount=amount, merchants=merchants,
                            payees=payees, country=cust.country, lat=cust.home_lat, lon=cust.home_lon,
                            device_id=cust.devices[0], card=card,
                            entry_mode="ecom" if is_card else None,
                            is_3ds=False if is_card else None,
                            auth_success=True, is_fraud=1, fraud_type="card_testing"))
        if rng.random() < 0.60:
            ts = t0 + timedelta(seconds=float(n * rng.uniform(30, 90)))
            rows.append(_txn(rng, cust, ts, channel=channel, amount=cust.amount_median * rng.uniform(8, 20),
                            merchants=merchants, payees=payees, country=cust.country,
                            lat=cust.home_lat, lon=cust.home_lon, device_id=cust.devices[0], card=card,
                            entry_mode="ecom" if is_card else None,
                            is_3ds=False if is_card else None, auth_success=True,
                            is_fraud=1, fraud_type="card_testing"))

    elif pattern == "velocity_burst":
        card = cust.cards[0] if (is_card and rng.random() < 0.70) else (rng.choice(cust.cards) if is_card else None)
        n = int(rng.integers(12, 21))
        span = float(rng.uniform(300, 600))
        for i in range(n):
            ts = t0 + timedelta(seconds=float(span * i / max(n - 1, 1)))
            amount = cust.amount_median * math.exp(rng.normal(0, 0.7))
            if rng.random() < 0.25:
                amount = float(round(amount / 100.0) * 100)
            rows.append(_txn(rng, cust, ts, channel=channel, amount=max(50.0, amount),
                            merchants=merchants, payees=payees, country=cust.country,
                            lat=cust.home_lat, lon=cust.home_lon, device_id=cust.devices[0],
                            card=card,
                            entry_mode=str(rng.choice(["ecom", "contactless"])) if is_card else None,
                            is_3ds=int(rng.random() < 0.40) if is_card else None,
                            auth_success=True, is_fraud=1, fraud_type="velocity_burst"))

    elif pattern == "amount_spike":
        n = int(rng.integers(1, 3))
        for i in range(n):
            ts = t0 + timedelta(minutes=float(10 * i))
            amount = cust.amount_median * math.exp(rng.normal(2.6, 0.55))
            country, lat, lon = _geo(rng, cust, travel_prob=0.25)
            card = cust.cards[0] if is_card else None
            beneficiary = None
            if not is_card and rng.random() < 0.60:
                beneficiary = f"payee{rng.integers(1_000_000_000, 9_999_999_999)}@bank{int(rng.integers(0, 4))}"
            rows.append(_txn(rng, cust, ts, channel=channel, amount=amount,
                            merchants=merchants, payees=payees, country=country, lat=lat, lon=lon,
                            device_id=cust.devices[0], card=card, beneficiary=beneficiary,
                            entry_mode="ecom" if (is_card and rng.random() < 0.70) else None,
                            is_3ds=False if (is_card and rng.random() < 0.70) else None,
                            auth_success=True if rng.random() < 0.80 else None,
                            is_fraud=1, fraud_type="amount_spike"))

    elif pattern == "account_takeover":
        country, lat, lon = _foreign_geo(rng, cust)
        device = f"DEV-STOLEN-{rng.integers(1_000_000, 9_999_999)}"
        card = cust.cards[0] if is_card else None
        steps = int(rng.integers(2, 4))
        amounts = [cust.amount_median * 0.40, cust.amount_median * 2.50, cust.amount_median * 6.00][:steps]
        for i, amount in enumerate(amounts):
            ts = t0 + timedelta(minutes=float(8 * i))
            rows.append(_txn(rng, cust, ts, channel=channel, amount=amount, merchants=merchants,
                            payees=payees, country=country, lat=lat, lon=lon, device_id=device,
                            card=card, entry_mode="ecom" if is_card else None,
                            is_3ds=False if is_card else None,
                            auth_success=bool(rng.random() < 0.75) if is_card else None,
                            is_fraud=1, fraud_type="account_takeover"))

    elif pattern == "geo_jump":
        country2, lat2, lon2 = _foreign_geo(rng, cust)
        card = cust.cards[0] if is_card else None
        t1 = t0 + timedelta(seconds=float(rng.uniform(0, 300)))
        t2 = t1 + timedelta(seconds=float(rng.uniform(300, 900)))
        rows.append(_txn(rng, cust, t1, channel=channel, amount=cust.amount_median * 1.5,
                        merchants=merchants, payees=payees, country=cust.country,
                        lat=cust.home_lat, lon=cust.home_lon, device_id=cust.devices[0], card=card,
                        is_fraud=1, fraud_type="geo_jump"))
        rows.append(_txn(rng, cust, t2, channel=channel, amount=cust.amount_median * rng.uniform(4, 12),
                        merchants=merchants, payees=payees, country=country2, lat=lat2, lon=lon2,
                        device_id=cust.devices[0], card=card,
                        is_fraud=1, fraud_type="geo_jump"))

    else:  # subtle: moderate signals, some labelled fraud that is hard to catch
        n = int(rng.integers(1, 3))
        for i in range(n):
            ts = t0 + timedelta(minutes=float(15 * i))
            amount = cust.amount_median * math.exp(rng.normal(1.2, 0.35))
            country, lat, lon = _geo(rng, cust, travel_prob=0.30)
            device = cust.devices[0] if rng.random() < 0.5 else f"DEV-NEW-{rng.integers(1_000_000, 9_999_999)}"
            card = cust.cards[0] if (is_card and rng.random() < 0.75) else (rng.choice(cust.cards) if is_card else None)
            rows.append(_txn(rng, cust, ts, channel=channel, amount=amount,
                            merchants=merchants, payees=payees, country=country, lat=lat, lon=lon,
                            device_id=device, card=card,
                            is_3ds=False if is_card else None,
                            auth_success=True, is_fraud=1, fraud_type="subtle"))
    return rows


def _hard_legit_rows(rng, cust, t0, merchants, payees, kind):
    rows = []
    if kind == "travel":
        country, lat, lon = _foreign_geo(rng, cust)
        device = f"DEV-TRAVEL-{rng.integers(1_000_000, 9_999_999)}"
        n = int(rng.integers(5, 12))
        for i in range(n):
            ts = t0 + timedelta(minutes=float(i * rng.uniform(60, 300)))
            rows.append(_txn(rng, cust, ts, channel="CARD" if rng.random() < 0.6 else "UPI",
                            amount=cust.amount_median * math.exp(rng.normal(0, 0.6)),
                            merchants=merchants, payees=payees, country=country, lat=lat, lon=lon,
                            device_id=device if i == 0 else cust.devices[0],
                            card=cust.cards[0], is_3ds=False, auth_success=True))
    else:  # small-business velocity: many legit payments, looks like a burst
        card = cust.cards[0]
        n = int(rng.integers(15, 26))
        for i in range(n):
            ts = t0 + timedelta(seconds=float(i * rng.uniform(15, 90)))
            rows.append(_txn(rng, cust, ts, channel="CARD", amount=float(rng.uniform(50, 800)),
                            merchants=merchants, payees=payees, country=cust.country,
                            lat=cust.home_lat, lon=cust.home_lon, device_id=cust.devices[0],
                            card=card, entry_mode="contactless", is_3ds=0, auth_success=True))
    return rows


def _inject_fraud(rng, customers, merchants, payees, n_fraud, start, days):
    if n_fraud <= 0:
        return []
    avg_len = 4
    n_seq = min(len(customers), max(1, n_fraud // avg_len))
    idx = rng.choice(len(customers), size=n_seq, replace=False)
    patterns = ["card_testing", "velocity_burst", "amount_spike",
                "account_takeover", "geo_jump", "subtle"]
    weights = [0.22, 0.22, 0.18, 0.18, 0.10, 0.10]
    rows = []
    budget = n_fraud
    for ci in idx:
        if budget <= 0:
            break
        t0 = start + timedelta(
            days=int(rng.integers(0, days)),
            hours=int(rng.integers(0, 24)),
            minutes=float(rng.uniform(0, 60)),
        )
        pattern = str(rng.choice(patterns, p=weights))
        block = _pattern_rows(rng, customers[int(ci)], t0, pattern, merchants, payees)
        # Keep the burst intact if it barely overflows; otherwise skip it.
        if len(block) > budget + 3:
            continue
        rows.extend(block)
        budget -= len(block)
    # Fill any remainder with single subtle frauds so the requested rate holds.
    guard = 0
    while budget > 0 and guard < 10 * n_fraud:
        guard += 1
        cust = customers[int(rng.integers(len(customers)))]
        t0 = start + timedelta(days=int(rng.integers(0, days)),
                               hours=int(rng.integers(0, 24)),
                               minutes=float(rng.uniform(0, 60)))
        rows.extend(_pattern_rows(rng, cust, t0, "subtle", merchants, payees)[:1])
        budget -= 1
    return rows[:n_fraud]


def generate_dataset(cfg: DataConfig | None = None) -> pd.DataFrame:
    """Generate a chronological, labelled UPI/card transaction table."""
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(cfg.seed)
    customers = _make_customers(rng, cfg.n_customers)
    merchants = _make_merchants(rng, 180)
    payees = [f"payee{i:07d}@bank{int(rng.integers(0, 4))}" for i in range(4000)]
    start = pd.Timestamp("2026-01-01T00:00:00Z")

    rows = []
    n_hard = max(1, int(0.004 * cfg.n_transactions))
    n_hard_events = n_hard * 16
    n_legit_target = int(cfg.n_transactions * (1 - cfg.fraud_rate)) - n_hard_events
    per_hour = n_legit_target / (cfg.days * 24)
    hour_weights = HOUR_WEIGHT / HOUR_WEIGHT.mean()
    for d in range(cfg.days):
        for h in range(24):
            k = int(rng.poisson(per_hour * hour_weights[h]))
            for _ in range(k):
                cust = customers[int(rng.integers(len(customers)))]
                ts = start + timedelta(days=d, hours=h, minutes=float(rng.uniform(0, 60)),
                                       seconds=float(rng.uniform(0, 60)))
                rows.append(_legit_txn(rng, cust, ts, merchants, payees))

    if len(rows) > n_legit_target:
        rows = rows[:n_legit_target]

    n_fraud_target = int(cfg.n_transactions * cfg.fraud_rate)
    fraud_rows = _inject_fraud(rng, customers, merchants, payees, n_fraud_target, start, cfg.days)
    rows.extend(fraud_rows)

    # Add a few legitimate-but-risky customers so false positives are realistic.
    hard_idx = rng.choice(len(customers), size=min(n_hard, len(customers)), replace=False)
    for ci in hard_idx:
        cust = customers[int(ci)]
        t0 = start + timedelta(days=int(rng.integers(0, cfg.days)),
                               hours=int(rng.integers(0, 24)),
                               minutes=float(rng.uniform(0, 60)))
        kind = "travel" if rng.random() < 0.5 else "business"
        rows.extend(_hard_legit_rows(rng, cust, t0, merchants, payees, kind))

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts").reset_index(drop=True)
    df["txn_id"] = [f"TXN{i + 1:08d}" for i in range(len(df))]
    df["is_fraud"] = df["is_fraud"].astype(int)
    df["fraud_type"] = df["fraud_type"].fillna("")
    df = df[COLUMNS]
    return df


def summary(df: pd.DataFrame) -> dict:
    """Dataset overview used in reports and the README."""
    fraud = df[df["is_fraud"] == 1]
    return {
        "rows": int(len(df)),
        "fraud_rows": int(len(fraud)),
        "fraud_rate": float(df["is_fraud"].mean()),
        "date_range": {
            "start": str(df["ts"].min()),
            "end": str(df["ts"].max()),
        },
        "fraud_by_type": {k: int(v) for k, v in fraud["fraud_type"].value_counts().items() if k},
        "by_channel": {
            ch: {"rows": int(len(g)), "fraud_rate": float(g["is_fraud"].mean())}
            for ch, g in df.groupby("channel")
        },
    }
