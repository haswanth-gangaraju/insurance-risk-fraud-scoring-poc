from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features


def score_dataframe(df: pd.DataFrame, artifacts_dir: Path) -> pd.DataFrame:
    risk_model = joblib.load(artifacts_dir / "risk_model.joblib")
    fraud_model = joblib.load(artifacts_dir / "fraud_model.joblib")

    X = build_features(df)
    out = df.copy()
    out["risk_probability"] = risk_model.predict_proba(X)[:, 1]
    out["fraud_probability"] = fraud_model.predict_proba(X)[:, 1]
    out["composite_alert_score"] = 0.6 * out["fraud_probability"] + 0.4 * out["risk_probability"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True, type=str)
    parser.add_argument("--input", required=True, type=str)
    parser.add_argument("--output", default="scored_output.csv", type=str)
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts)
    input_path = Path(args.input)
    output_path = Path(args.output)

    df = pd.read_csv(input_path)
    scored = score_dataframe(df, artifacts_dir)
    scored.to_csv(output_path, index=False)
    print(f"Saved scored output to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
