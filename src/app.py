from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import build_features

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
risk_model = None
fraud_model = None

app = FastAPI(title="Urban Jungle Risk-Fraud Scoring POC", version="1.0.0")


class QuoteRequest(BaseModel):
    property_value: float = Field(..., gt=0)
    annual_income: float = Field(..., gt=0)
    years_no_claim: int = Field(..., ge=0)
    past_claim_count: int = Field(..., ge=0)
    quote_hour: int = Field(..., ge=0, le=23)
    quote_day_of_week: int = Field(..., ge=0, le=6)
    device_change_count_30d: int = Field(..., ge=0)
    email_age_days: int = Field(..., ge=1)
    address_change_count_12m: int = Field(..., ge=0)
    session_velocity_score: float = Field(..., ge=0, le=1)
    policy_tenure_months: int = Field(..., ge=0)


@app.on_event("startup")
def load_artifacts() -> None:
    global risk_model, fraud_model
    risk_model = joblib.load(ARTIFACTS_DIR / "risk_model.joblib")
    fraud_model = joblib.load(ARTIFACTS_DIR / "fraud_model.joblib")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score")
def score(payload: QuoteRequest) -> dict:
    row = pd.DataFrame([payload.model_dump()])
    X = build_features(row)

    risk_probability = float(risk_model.predict_proba(X)[0][1])
    fraud_probability = float(fraud_model.predict_proba(X)[0][1])
    composite_alert_score = 0.6 * fraud_probability + 0.4 * risk_probability

    return {
        "risk_probability": round(risk_probability, 4),
        "fraud_probability": round(fraud_probability, 4),
        "composite_alert_score": round(composite_alert_score, 4),
    }
