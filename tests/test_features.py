import pandas as pd

from src.features import MODEL_FEATURES, build_features


def test_build_features_has_expected_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "property_value": 320000,
                "annual_income": 55000,
                "years_no_claim": 3,
                "past_claim_count": 1,
                "quote_hour": 23,
                "quote_day_of_week": 5,
                "device_change_count_30d": 2,
                "email_age_days": 20,
                "address_change_count_12m": 1,
                "session_velocity_score": 0.74,
                "policy_tenure_months": 0,
            }
        ]
    )

    out = build_features(df)

    assert list(out.columns) == MODEL_FEATURES
    assert out.loc[0, "night_quote_flag"] == 1
    assert out.loc[0, "claim_free_ratio"] == 1.5
