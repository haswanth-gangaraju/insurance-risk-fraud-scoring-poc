# Urban Jungle Data Scientist POC

POC project for a UK insurance context with two production-style ML tasks:
- `risk_model`: predict elevated claim risk for quote eligibility/pricing support
- `fraud_model`: predict behavioral fraud likelihood from quote/session signals

## Why this fits the role
- Uses Python + scikit-learn for end-to-end model delivery.
- Covers feature engineering, model validation, thresholding, and lightweight deployment.
- Demonstrates business-aligned outputs relevant to pricing, risk assessment, and fraud detection.

## Project structure
```text
insurance-risk-fraud-scoring-poc/
  README.md
  requirements.txt
  src/
    __init__.py
    data_generation.py
    features.py
    train.py
    predict.py
    app.py
  tests/
    test_features.py
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train models
```bash
python -m src.train --rows 6000 --output-dir artifacts
```

This command:
- generates synthetic quote + policy data
- trains `risk_model` and `fraud_model`
- saves model artifacts and metrics in `artifacts/`

## Run batch predictions
```bash
python -m src.predict --artifacts artifacts --input artifacts/sample_scoring_input.csv
```

## Run API
```bash
uvicorn src.app:app --reload --port 8000
```

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/score" ^
  -H "Content-Type: application/json" ^
  -d "{\"property_value\":350000,\"annual_income\":52000,\"years_no_claim\":2,\"past_claim_count\":1,\"quote_hour\":23,\"quote_day_of_week\":5,\"device_change_count_30d\":2,\"email_age_days\":15,\"address_change_count_12m\":1,\"session_velocity_score\":0.78,\"policy_tenure_months\":0}"
```

## Test
```bash
pytest -q
```
