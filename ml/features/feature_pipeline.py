import numpy as np
import pandas as pd

KEYS = ["SKU_ID", "Region"]
LAGS = list(range(1, 13)) + [18, 24]
CATEGORICAL = ["SKU_ID", "Region", "Product_Family", "Business_Unit",
               "Customer_Name", "Sales_Channel", "Powertrain_Application",
               "Lifecycle_Status", "Size_Class", "Demand_Profile"]
KNOWN_NUMERIC = ["Year", "Month", "Quarter", "Month_sin", "Month_cos",
                 "lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "lag_18",
                 "lag_24", "roll_mean_3", "roll_mean_6", "roll_mean_12",
                 "roll_std_3", "roll_std_6", "roll_std_12", "ADI", "CV2",
                 "zero_ratio", "recent_growth"]

def make_features(df, target="Demand_Observed"):
    # Calendar-key joins are used instead of row shifts so a missing month
    # remains missing rather than incorrectly treating an older row as lag-1.
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.to_period("M").dt.to_timestamp()
    out = out.sort_values(KEYS + ["Date"]).drop_duplicates(KEYS + ["Date"], keep="last")
    out["Year"] = out["Date"].dt.year.astype("int16")
    out["Month"] = out["Date"].dt.month.astype("int8")
    out["Quarter"] = out["Date"].dt.quarter.astype("int8")
    out["Month_sin"] = np.sin(2 * np.pi * out["Month"] / 12).astype("float32")
    out["Month_cos"] = np.cos(2 * np.pi * out["Month"] / 12).astype("float32")

    source = out[KEYS + ["Date", target]].copy()
    for lag in LAGS:
        shifted = source.copy()
        shifted["Date"] = shifted["Date"] + pd.DateOffset(months=lag)
        shifted = shifted.rename(columns={target: f"lag_{lag}"})
        out = out.merge(shifted[KEYS + ["Date", f"lag_{lag}"]],
                        on=KEYS + ["Date"], how="left", validate="one_to_one")
        out[f"lag_{lag}"] = pd.to_numeric(out[f"lag_{lag}"], errors="coerce").astype("float32")

    for w in [3, 6, 12]:
        lag_cols = [f"lag_{i}" for i in range(1, w + 1)]
        out[f"roll_mean_{w}"] = out[lag_cols].mean(axis=1).astype("float32")
        out[f"roll_std_{w}"] = out[lag_cols].std(axis=1, ddof=1).fillna(0).astype("float32")
    return out

def feature_columns(df):
    # Strict allow-list: excludes current-month target, shipment, stockout outcome,
    # revenue, price and any contemporaneous post-outcome field.
    return [c for c in CATEGORICAL + KNOWN_NUMERIC if c in df.columns]
