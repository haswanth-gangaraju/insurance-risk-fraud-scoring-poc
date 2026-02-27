from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_generation import generate_dataset
from src.features import build_features


def make_risk_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1200)),
        ]
    )


def make_fraud_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=240,
        max_depth=8,
        min_samples_leaf=6,
        random_state=42,
    )


def _evaluate(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
    }


def train_models(df: pd.DataFrame) -> Tuple[Pipeline, RandomForestClassifier, Dict[str, Dict[str, float]]]:
    X = build_features(df)
    y_risk = df["target_risk"]
    y_fraud = df["target_fraud"]

    X_train, X_test, yr_train, yr_test = train_test_split(
        X, y_risk, test_size=0.25, random_state=42, stratify=y_risk
    )
    _, _, yf_train, yf_test = train_test_split(
        X, y_fraud, test_size=0.25, random_state=42, stratify=y_fraud
    )

    risk_model = make_risk_model()
    risk_model.fit(X_train, yr_train)
    risk_prob = risk_model.predict_proba(X_test)[:, 1]

    fraud_model = make_fraud_model()
    fraud_model.fit(X_train, yf_train)
    fraud_prob = fraud_model.predict_proba(X_test)[:, 1]

    metrics = {
        "risk_model": _evaluate(yr_test, risk_prob, threshold=0.5),
        "fraud_model": _evaluate(yf_test, fraud_prob, threshold=0.5),
    }
    return risk_model, fraud_model, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = generate_dataset(n_rows=args.rows)
    risk_model, fraud_model, metrics = train_models(data)

    joblib.dump(risk_model, output_dir / "risk_model.joblib")
    joblib.dump(fraud_model, output_dir / "fraud_model.joblib")

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    sample_input = data.drop(columns=["target_risk", "target_fraud"]).head(25)
    sample_input.to_csv(output_dir / "sample_scoring_input.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(f"Saved artifacts to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
