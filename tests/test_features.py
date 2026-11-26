import pandas as pd
from ml.features.feature_pipeline import make_features

def test_lag_features_are_calendar_shifted():
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01"]),
        "SKU_ID": ["A"]*3, "Region": ["India"]*3,
        "Demand_Observed": [10, 30, 40]
    })
    out = make_features(df)
    assert pd.isna(out.loc[0, "lag_1"])
    # February is missing, so March lag-1 must remain missing (not January's 10).
    assert pd.isna(out.loc[1, "lag_1"])
    assert out.loc[2, "lag_1"] == 30
