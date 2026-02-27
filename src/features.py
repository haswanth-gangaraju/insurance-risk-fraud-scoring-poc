from __future__ import annotations

from typing import List

import pandas as pd

BASE_FEATURES: List[str] = [
    "property_value",
    "annual_income",
    "years_no_claim",
    "past_claim_count",
    "quote_hour",
    "quote_day_of_week",
    "device_change_count_30d",
    "email_age_days",
    "address_change_count_12m",
    "session_velocity_score",
    "policy_tenure_months",
]

MODEL_FEATURES: List[str] = BASE_FEATURES + [
    "claim_free_ratio",
    "night_quote_flag",
    "income_to_value_ratio",
    "identity_change_score",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()

    required = set(BASE_FEATURES)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame["claim_free_ratio"] = frame["years_no_claim"] / (frame["past_claim_count"] + 1)
    frame["night_quote_flag"] = ((frame["quote_hour"] >= 22) | (frame["quote_hour"] <= 4)).astype(int)
    frame["income_to_value_ratio"] = frame["annual_income"] / frame["property_value"].clip(lower=1.0)
    frame["identity_change_score"] = (
        frame["device_change_count_30d"] * 0.55 + frame["address_change_count_12m"] * 0.45
    )

    return frame[MODEL_FEATURES]
