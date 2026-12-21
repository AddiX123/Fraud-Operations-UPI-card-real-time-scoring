"""SHAP explanations translated into business-facing reason codes.

Every flagged transaction carries up to K top contributors with their SHAP
values, plus human-readable reason codes and concrete numbers ("12 transactions
in the last hour, baseline 1.2"). Contributions are computed with exact tree SHAP on the cost-sensitive
supervised model (CatBoost's built-in SHAP or sklearn TreeSHAP); the
Isolation Forest score is reported separately because it is an unsupervised
signal, not a feature attribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier

from .features import FEATURES

FEATURE_LABELS = {
    "hour": "Hour of day",
    "dow": "Day of week",
    "is_night": "Night-time transaction",
    "is_weekend": "Weekend",
    "is_round_amount": "Round amount",
    "amount": "Amount",
    "log_amount": "Log amount",
    "amount_ratio_user": "Amount vs. customer median",
    "amount_robust_z": "Robust amount z-score",
    "cnt_5m_user": "Transactions (5 min, customer)",
    "cnt_1h_user": "Transactions (1h, customer)",
    "cnt_24h_user": "Transactions (24h, customer)",
    "sum_amt_24h_user": "Amount sum (24h, customer)",
    "distinct_cards_24h_user": "Distinct cards (24h)",
    "distinct_merchants_24h_user": "Distinct merchants (24h)",
    "gap_prev_user_s": "Seconds since previous customer txn",
    "cnt_1h_card": "Transactions (1h, card)",
    "cnt_24h_card": "Transactions (24h, card)",
    "sum_amt_1h_card": "Amount sum (1h, card)",
    "distinct_merchants_1h_card": "Distinct merchants (1h, card)",
    "gap_prev_card_s": "Seconds since previous card txn",
    "device_cnt_24h": "Transactions on device (24h)",
    "device_age_hours": "Device age",
    "new_device": "New device",
    "dist_home_km": "Distance from home",
    "dist_prev_km": "Distance from previous txn",
    "gap_prev_geo_s": "Seconds since previous geo position",
    "implied_speed_kmh": "Implied travel speed",
    "impossible_travel": "Impossible travel",
    "countries_24h": "Countries in 24h",
    "country_change_24h": "Country change (24h)",
    "beneficiary_cnt_24h": "Transactions to payee (24h)",
    "is_new_beneficiary": "New payee/beneficiary",
    "beneficiary_amount_ratio": "Amount vs. payee median",
    "merchant_cnt_1h": "Transactions at merchant (1h)",
    "merchant_first_time_customer": "New merchant for customer",
    "merchant_amount_ratio": "Amount vs. merchant median",
    "mcc_risk": "MCC risk score",
    "entry_mode_risk": "Entry mode risk",
    "is_3ds": "3-D Secure used",
    "auth_success": "Authentication success",
    "is_card": "Card transaction",
    "card_tenure_days": "Card/account age",
}

# feature -> (reason code, short title, severity)
REASON_META = {
    "cnt_5m_user": ("RC_VELOCITY_5M", "Extreme velocity (5 minutes)", "high"),
    "cnt_1h_user": ("RC_VELOCITY_1H", "High transaction velocity (1h)", "high"),
    "cnt_24h_user": ("RC_VELOCITY_24H", "Elevated transaction volume (24h)", "medium"),
    "cnt_1h_card": ("RC_CARD_VELOCITY_1H", "Card velocity (1h)", "high"),
    "cnt_24h_card": ("RC_CARD_VELOCITY_24H", "Card velocity (24h)", "medium"),
    "sum_amt_1h_card": ("RC_CARD_SPEND_1H", "Unusual card spend in 1h", "high"),
    "sum_amt_24h_user": ("RC_USER_SPEND_24H", "Unusual customer spend in 24h", "medium"),
    "amount_ratio_user": ("RC_AMOUNT_SPIKE", "Amount far above customer norm", "high"),
    "amount_robust_z": ("RC_AMOUNT_ZSCORE", "Amount outlier vs. customer history", "high"),
    "impossible_travel": ("RC_IMPOSSIBLE_TRAVEL", "Impossible travel", "high"),
    "new_device": ("RC_NEW_DEVICE", "New/unfamiliar device", "high"),
    "device_age_hours": ("RC_DEVICE_AGE", "Very new device", "medium"),
    "device_cnt_24h": ("RC_DEVICE_VELOCITY", "Device used for many transactions", "medium"),
    "dist_home_km": ("RC_UNUSUAL_LOCATION", "Unusual location vs. home", "medium"),
    "country_change_24h": ("RC_COUNTRY_CHANGE", "Multiple countries in 24h", "high"),
    "is_new_beneficiary": ("RC_NEW_BENEFICIARY", "New UPI payee/beneficiary", "medium"),
    "beneficiary_cnt_24h": ("RC_BENEFICIARY_VELOCITY", "Repeated payments to same payee", "medium"),
    "beneficiary_amount_ratio": ("RC_BENEFICIARY_AMOUNT", "Amount vs. payee history", "medium"),
    "merchant_cnt_1h": ("RC_MERCHANT_VELOCITY", "Merchant seen many times in 1h", "high"),
    "merchant_first_time_customer": ("RC_NEW_MERCHANT", "New merchant for customer", "low"),
    "merchant_amount_ratio": ("RC_MERCHANT_AMOUNT", "Amount vs. merchant norm", "medium"),
    "mcc_risk": ("RC_HIGH_RISK_MCC", "High-risk merchant category", "medium"),
    "entry_mode_risk": ("RC_ENTRY_MODE", "Risky entry mode", "low"),
    "is_3ds": ("RC_NO_3DS", "No 3-D Secure challenge", "medium"),
    "auth_success": ("RC_AUTH_FAILURE", "Authentication failed", "high"),
    "card_tenure_days": ("RC_NEW_CARD", "New card/account", "low"),
    "is_round_amount": ("RC_ROUND_AMOUNT", "Round-number amount", "low"),
    "is_night": ("RC_NIGHT", "Night-time transaction", "low"),
    "gap_prev_geo_s": ("RC_GAP_PREV_GEO", "Gap since previous geo position", "low"),
    "gap_prev_card_s": ("RC_GAP_PREV_CARD", "Gap since previous card txn", "low"),
    "hour": ("RC_HOUR", "Time of day", "low"),
    "is_card": ("RC_CHANNEL_CONTEXT", "Transaction channel", "low"),
    "gap_prev_user_s": ("RC_GAP_PREV_USER", "Gap since previous customer txn", "low"),
}


def _money(x: float) -> str:
    return f"₹{x:,.0f}"


_COUNT_FEATURES = {
    "cnt_5m_user", "cnt_1h_user", "cnt_24h_user", "distinct_cards_24h_user",
    "distinct_merchants_24h_user", "cnt_1h_card", "cnt_24h_card",
    "distinct_merchants_1h_card", "device_cnt_24h", "countries_24h",
    "beneficiary_cnt_24h", "merchant_cnt_1h",
}
_RATIO_FEATURES = {"amount_ratio_user", "beneficiary_amount_ratio", "merchant_amount_ratio"}


def _reason_material(feature: str, value: float, baseline: float) -> bool:
    """Filter out features whose value is normal for the customer so reason
    codes explain the alert instead of describing the baseline."""
    if feature in _COUNT_FEATURES:
        return value > max(baseline * 1.5, baseline + 2)
    if feature in _RATIO_FEATURES:
        return value >= 1.5
    if feature == "amount_robust_z":
        return abs(value) >= 4
    return True


def _direction(shap_value: float) -> str:
    return "increases_risk" if shap_value >= 0 else "lowers_risk"


def _severity(code: str, shap_value: float, base: str) -> str:
    if base == "high":
        return "high"
    if abs(shap_value) > 0.5:
        return "high" if base == "medium" else "medium"
    return base if base in ("medium", "low") else "medium"


class _CatBoostShap:
    """Exact tree SHAP via CatBoost's built-in implementation (needs a Pool)."""

    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = list(feature_names)

    def shap_values(self, X, check_additivity=False):
        from catboost import Pool

        pool = Pool(np.asarray(X), feature_names=self.feature_names)
        sv = np.asarray(self.model.get_feature_importance(data=pool, type="ShapValues"), dtype=float)
        if sv.ndim == 3:
            sv = sv[:, :, 1]  # class-1 contributions
        return sv


class TransactionExplainer:
    def __init__(
        self,
        forest,
        baselines: dict[str, float] | None = None,
        feature_names: list[str] | None = None,
        top_k: int = 5,
    ):
        self.feature_names = list(feature_names or FEATURES)
        self.baselines = baselines or {}
        self.top_k = top_k
        if isinstance(forest, CatBoostClassifier):
            self.explainer = _CatBoostShap(forest, self.feature_names)
        else:
            self.explainer = shap.TreeExplainer(forest, model_output="raw")

    # ------------------------------------------------------------------ public
    def explain(
        self,
        txn: dict,
        features: dict[str, float],
        probability: float,
        risk: float,
        threshold: float | None = None,
        positive_only: bool = False,
        material_reasons: bool = True,
    ) -> dict:
        x = np.asarray([[features[f] for f in self.feature_names]], dtype=float)
        sv = self.explainer.shap_values(x, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) == 2 else sv[0]
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 3:
            # shap returns (n_samples, n_features, n_classes) for classifiers
            if sv.shape[-1] == 2:
                sv = sv[0, :, 1] if sv.shape[0] == 1 else sv[:, :, 1]
            elif sv.shape[0] == 1:
                sv = sv[0]
        if sv.ndim == 2:
            if sv.shape[0] == 1 and sv.shape[1] == len(self.feature_names):
                sv = sv[0]
            elif sv.shape[1] == 1 and sv.shape[0] == len(self.feature_names):
                sv = sv[:, 0]
            elif sv.size == len(self.feature_names):
                sv = sv.reshape(-1)
        if sv.shape[0] != len(self.feature_names):
            # defensive: flatten any unexpected but correctly sized output
            sv = sv.reshape(-1)[: len(self.feature_names)]

        order = np.argsort(-np.abs(sv))[: self.top_k]
        contributions = [
            {
                "feature": self.feature_names[i],
                "label": FEATURE_LABELS.get(self.feature_names[i], self.feature_names[i]),
                "shap_value": float(sv[i]),
                "value": float(features.get(self.feature_names[i], 0.0)),
            }
            for i in order
        ]

        # Reason codes justify the decision: for alerts, only upward
        # contributors. For audit/review contexts (positive_only=False) the
        # strongest drivers in either direction are shown.
        if positive_only:
            chosen = [i for i in order if sv[i] > 0]
            if not chosen:
                chosen = [order[0]] if len(order) else []
        else:
            chosen = list(order)

        reasons = []
        for i in chosen:
            name = self.feature_names[i]
            value = float(features.get(name, 0.0))
            if name == "entry_mode_risk" and value < 0.3:
                continue  # not a risk factor at low-risk entry modes
            if name == "gap_prev_card_s" and txn.get("channel") != "CARD":
                continue  # card-history gap is not the right story for UPI
            if material_reasons and not _reason_material(name, value, float(self.baselines.get(name, 0.0))):
                continue
            if abs(sv[i]) < 1e-9:
                continue
            reasons.append(self._build_reason(txn, features, name, value, float(sv[i])))
        if not reasons:
            top = float(sv[order[0]]) if len(order) else 0.0
            reasons.append(
                {
                    "code": "RC_ENSEMBLE_THRESHOLD",
                    "title": "Risk above deployed threshold",
                    "detail": (
                        f"Risk score {risk:.3f} exceeds the deployed threshold {threshold:.3f} "
                        f"(calibrated probability {probability:.1%}); the ensemble combines "
                        f"supervised and anomaly signals."
                        + (f" Strongest SHAP contributor: {self.feature_names[order[0]]} ({top:+.3f})."
                           if len(order) else "")
                    ),
                    "direction": _direction(top),
                    "contribution": top,
                    "severity": "high",
                }
            )

        return {
            "reason_codes": reasons[: self.top_k],
            "contributions": contributions,
            "probability": float(probability),
            "risk_score": float(risk),
        }

    # ----------------------------------------------------------------- internal
    def _build_reason(
        self, txn: dict, features: dict[str, float], feature: str, value: float, shap_value: float
    ) -> dict:
        code, title, base_severity = REASON_META.get(
            feature, (f"RC_{feature.upper()}", FEATURE_LABELS.get(feature, feature), "low")
        )
        baseline = float(self.baselines.get(feature, 0.0))
        detail = self._detail(txn, features, feature, value, baseline, shap_value)
        return {
            "code": code,
            "title": title,
            "detail": detail,
            "direction": _direction(shap_value),
            "contribution": float(shap_value),
            "severity": _severity(code, shap_value, base_severity),
        }

    def _detail(
        self,
        txn: dict,
        features: dict[str, float],
        feature: str,
        value: float,
        baseline: float,
        shap_value: float,
    ) -> str:
        v = value
        b = baseline
        if feature in ("cnt_5m_user", "cnt_1h_user", "cnt_24h_user", "cnt_1h_card", "cnt_24h_card"):
            window = {"cnt_5m_user": "5 minutes", "cnt_1h_user": "1 hour",
                      "cnt_24h_user": "24 hours", "cnt_1h_card": "1 hour",
                      "cnt_24h_card": "24 hours"}[feature]
            scope = "card/account" if "card" in feature else "customer"
            return f"{v:,.0f} {scope} transactions in the last {window} (typical: {b:,.1f})"
        if feature in ("sum_amt_1h_card", "sum_amt_24h_user"):
            window = "1 hour" if feature == "sum_amt_1h_card" else "24 hours"
            return f"₹{v:,.0f} spent in the last {window} (typical: ₹{b:,.0f})"
        if feature == "amount_ratio_user":
            typical = txn["amount"] / v if v and v > 0 else 0
            return (f"Amount is {v:,.1f}x the customer's historical median "
                    f"(₹{txn['amount']:,.0f} vs ~₹{typical:,.0f})")
        if feature == "amount_robust_z":
            return f"Robust z-score {v:,.1f} against the customer's own amount distribution (median {b:,.1f})"
        if feature == "impossible_travel":
            minutes = features.get("gap_prev_geo_s", 0.0) / 60.0
            return (f"{features.get('dist_prev_km', 0.0):,.0f} km between transactions "
                    f"{minutes:,.0f} min apart implies {features.get('implied_speed_kmh', 0.0):,.0f} km/h")
        if feature == "new_device":
            return f"Device {txn.get('device_id', 'unknown')} has never been seen for this customer"
        if feature == "device_age_hours":
            return f"Device age {v:,.1f} hours (first seen by this customer)"
        if feature == "device_cnt_24h":
            return f"Device used for {v:,.0f} transactions in 24h (typical: {b:,.1f})"
        if feature == "dist_home_km":
            return f"{v:,.0f} km from the customer's usual location (typical: {b:,.1f} km)"
        if feature == "country_change_24h":
            return f"{int(value)} countries in the last 24h"
        if feature == "is_new_beneficiary":
            return f"UPI payee {txn.get('beneficiary') or 'unknown'} has not been paid before"
        if feature == "beneficiary_cnt_24h":
            return f"{v:,.0f} payments to this payee in 24h (typical: {b:,.1f})"
        if feature == "beneficiary_amount_ratio":
            return f"Amount is {v:,.1f}x the historical median for this payee"
        if feature == "merchant_cnt_1h":
            return f"Merchant had {v:,.0f} transactions in the last hour (typical: {b:,.1f})"
        if feature in ("distinct_merchants_1h_card", "distinct_merchants_24h_user"):
            window = "hour" if "1h" in feature else "24 hours"
            return f"{v:,.0f} distinct merchants in the last {window} (typical: {b:,.1f})"
        if feature == "countries_24h":
            return f"{v:,.0f} countries in 24h (typical: {b:,.1f})"
        if feature == "merchant_first_time_customer":
            return "Merchant has never been used by this customer"
        if feature == "merchant_amount_ratio":
            return f"Amount is {v:,.1f}x the merchant's typical transaction size"
        if feature == "mcc_risk":
            return f"MCC {txn.get('mcc', 'unknown')} risk score {v:,.2f}"
        if feature == "entry_mode_risk":
            return f"Entry mode '{txn.get('entry_mode', 'unknown')}' has risk {v:,.2f}"
        if feature == "hour":
            period = "night-time" if v < 6 or v >= 22 else "daytime"
            return f"{int(v):02d}:00 ({period}; typical {int(b):02d}:00)"
        if feature == "gap_prev_card_s":
            return f"{v:,.0f}s since the previous card transaction (typical: {b:,.0f}s)"
        if feature == "gap_prev_user_s":
            return f"{v:,.0f}s since the customer's previous transaction (typical: {b:,.0f}s)"
        if feature == "gap_prev_geo_s":
            return f"{v:,.0f}s since the previous geo position (typical: {b:,.0f}s)"
        if feature == "is_card":
            return "Card transaction (CARD channel)" if value else "UPI transfer (UPI channel)"
        if feature == "is_3ds":
            if value == 0:
                return "No 3-D Secure challenge on a card-not-present transaction"
            return "3-D Secure was not used as expected for this entry mode"
        if feature == "auth_success":
            return "Authentication did not succeed"
        if feature == "card_tenure_days":
            return f"Card/account age {v:,.0f} days"
        if feature == "is_round_amount":
            return "Round-number amount, common in fraud testing"
        if feature == "is_night":
            return "Transaction occurred during the customer's night window"
        if feature == "amount":
            return f"₹{v:,.2f} transaction amount"
        if feature == "log_amount":
            return f"log1p(amount) = {v:,.2f}"
        return f"{FEATURE_LABELS.get(feature, feature)} = {v:,.4g} (contribution {shap_value:+.3f})"
