from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataset(n_rows: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    property_value = rng.normal(325_000, 110_000, n_rows).clip(60_000, 1_250_000)
    annual_income = rng.normal(48_000, 18_000, n_rows).clip(14_000, 240_000)
    years_no_claim = rng.integers(0, 12, n_rows)
    past_claim_count = rng.poisson(0.7, n_rows).clip(0, 7)
    quote_hour = rng.integers(0, 24, n_rows)
    quote_day_of_week = rng.integers(0, 7, n_rows)
    device_change_count_30d = rng.poisson(0.6, n_rows).clip(0, 8)
    email_age_days = rng.integers(1, 5000, n_rows)
    address_change_count_12m = rng.poisson(0.4, n_rows).clip(0, 6)
    session_velocity_score = rng.uniform(0.0, 1.0, n_rows)
    policy_tenure_months = rng.integers(0, 130, n_rows)

    risk_logit = (
        1.0
        + 0.35 * past_claim_count
        - 0.25 * years_no_claim
        + 0.85 * (annual_income < 28_000).astype(int)
        + 0.45 * (property_value > 650_000).astype(int)
        + 0.35 * (policy_tenure_months == 0).astype(int)
        + rng.normal(0, 0.8, n_rows)
    )
    risk_prob = _sigmoid(risk_logit)
    target_risk = rng.binomial(1, risk_prob)

    fraud_logit = (
        -1.2
        + 1.3 * (quote_hour >= 22).astype(int)
        + 1.4 * (quote_hour <= 4).astype(int)
        + 0.9 * device_change_count_30d
        + 0.75 * address_change_count_12m
        + 1.0 * (email_age_days < 30).astype(int)
        + 1.1 * session_velocity_score
        + 0.5 * (policy_tenure_months == 0).astype(int)
        + rng.normal(0, 0.9, n_rows)
    )
    fraud_prob = _sigmoid(fraud_logit)
    target_fraud = rng.binomial(1, fraud_prob)

    return pd.DataFrame(
        {
            "property_value": property_value.round(2),
            "annual_income": annual_income.round(2),
            "years_no_claim": years_no_claim,
            "past_claim_count": past_claim_count,
            "quote_hour": quote_hour,
            "quote_day_of_week": quote_day_of_week,
            "device_change_count_30d": device_change_count_30d,
            "email_age_days": email_age_days,
            "address_change_count_12m": address_change_count_12m,
            "session_velocity_score": session_velocity_score.round(4),
            "policy_tenure_months": policy_tenure_months,
            "target_risk": target_risk,
            "target_fraud": target_fraud,
        }
    )
