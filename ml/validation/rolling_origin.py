import gc
import pandas as pd
from ml.features.feature_pipeline import make_features, feature_columns
from ml.models.baselines import seasonal_naive
from ml.validation.metrics import metrics

# Complete 19-month windows ending no later than 2026-10.
ORIGINS = ["2022-10-01", "2023-04-01", "2023-10-01",
           "2024-04-01", "2024-10-01", "2025-03-01"]

def run_baseline_backtest(df):
    results = []
    df = df.sort_values(["SKU_ID", "Region", "Date"])
    for origin in ORIGINS:
        cutoff = pd.Timestamp(origin)
        horizon_end = cutoff + pd.DateOffset(months=19)
        train = df[df["Date"] <= cutoff]
        valid = df[(df["Date"] > cutoff) & (df["Date"] <= horizon_end)]
        preds, actual = [], []
        for key, g in valid.groupby(["SKU_ID", "Region"]):
            h = train[(train["SKU_ID"] == key[0]) & (train["Region"] == key[1])]
            if h.empty:
                p = [0.0] * len(g)
            else:
                p = seasonal_naive(h["Demand_Observed"].values, len(g))
            preds.extend(p)
            actual.extend(g["Demand_Observed"].values)
        m = metrics(actual, preds)
        m["origin"] = origin
        m["model"] = "SeasonalNaive"
        results.append(m)
        del train, valid
        gc.collect()
    return pd.DataFrame(results)
