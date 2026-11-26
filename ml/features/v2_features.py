import numpy as np
import pandas as pd

KEYS = ["SKU_ID", "Region"]
STATIC_CATEGORICAL = [
    "Product_Family", "Business_Unit", "Powertrain_Application",
    "Size_Class", "Sales_Channel"
]
LAGS = list(range(1, 13)) + [18, 24]
WINDOWS = [3, 6, 12]

def make_v2_features(history):
    """Build only fold-safe columns; avoid copying wide audit/stockout columns."""
    keep = [c for c in KEYS + ["Date", "Demand_Observed"] + STATIC_CATEGORICAL
            if c in history.columns]
    out = history[keep].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    out = out.dropna(subset=["Date", "SKU_ID", "Region"])
    out = out.sort_values(KEYS + ["Date"]).drop_duplicates(KEYS + ["Date"], keep="last")
    out["Year"] = out["Date"].dt.year.astype("int16")
    out["Month"] = out["Date"].dt.month.astype("int8")
    out["Quarter"] = out["Date"].dt.quarter.astype("int8")
    out["Month_sin"] = np.sin(2 * np.pi * out["Month"] / 12).astype("float32")
    out["Month_cos"] = np.cos(2 * np.pi * out["Month"] / 12).astype("float32")

    source = out[KEYS + ["Date", "Demand_Observed"]].copy()
    for lag in LAGS:
        shifted = source.copy()
        shifted["Date"] = shifted["Date"] + pd.DateOffset(months=lag)
        shifted = shifted.rename(columns={"Demand_Observed": f"lag_{lag}"})
        out = out.merge(shifted[KEYS + ["Date", f"lag_{lag}"]],
                        on=KEYS + ["Date"], how="left", validate="one_to_one")
        out[f"lag_{lag}"] = pd.to_numeric(out[f"lag_{lag}"], errors="coerce").astype("float32")
        del shifted

    for window in WINDOWS:
        lag_cols = [f"lag_{i}" for i in range(1, window + 1)]
        out[f"roll_mean_{window}"] = out[lag_cols].mean(axis=1).astype("float32")
        out[f"roll_std_{window}"] = out[lag_cols].std(axis=1, ddof=1).fillna(0).astype("float32")
    return out

def v2_feature_columns(frame):
    cats = ["SKU_ID", "Region"] + [c for c in STATIC_CATEGORICAL if c in frame]
    nums = ["Year", "Month", "Quarter", "Month_sin", "Month_cos"] + [
        f"lag_{x}" for x in [1, 2, 3, 6, 12, 18, 24]
    ] + [f"roll_mean_{x}" for x in WINDOWS] + [f"roll_std_{x}" for x in WINDOWS]
    return [c for c in cats + nums if c in frame.columns]
