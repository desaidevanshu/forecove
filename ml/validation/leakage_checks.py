import pandas as pd

def assert_no_future_lags(feature_df):
    df = feature_df.sort_values(["SKU_ID", "Region", "Date"]).copy()
    for lag in [1, 2, 3, 6, 12, 18, 24]:
        col = f"lag_{lag}"
        if col not in df:
            continue
        expected = df.groupby(["SKU_ID", "Region"])["Demand_Observed"].shift(lag)
        # Compare only where both values exist.
        mask = expected.notna() & df[col].notna()
        if mask.any() and not (expected[mask].astype(float).round(5).values ==
                               df.loc[mask, col].astype(float).round(5).values).all():
            raise AssertionError(f"Leakage/lag alignment check failed for {col}")
    return True
