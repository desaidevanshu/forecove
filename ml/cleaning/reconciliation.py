import pandas as pd
import numpy as np

def reconcile_train(train):
    out = train.copy()
    if "Date" in out:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
        out["Year"] = out["Date"].dt.year
        out["Month"] = out["Date"].dt.month
    for c in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out["negative_units_flag"] = out["Units_Sold"].lt(0).fillna(False)
    out["invalid_price_flag"] = out["Unit_Price_USD"].le(0).fillna(False)
    if {"Units_Sold", "Unit_Price_USD", "Revenue_USD"}.issubset(out.columns):
        expected = out["Units_Sold"] * out["Unit_Price_USD"]
        out["revenue_mismatch_flag"] = (
            (out["Revenue_USD"] - expected).abs() > np.maximum(1.0, expected.abs() * 0.01)
        ).fillna(False)
    else:
        out["revenue_mismatch_flag"] = False
    # Do not silently clip negatives: preserve them for the anomaly register.
    return out
