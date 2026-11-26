import pandas as pd
import numpy as np

def detect_anomalies(df):
    out = df.copy()
    out["Anomaly_Type"] = ""
    out["Anomaly_Reason"] = ""
    for flag, label, reason in [
        ("negative_units_flag", "data_error_candidate", "Negative reported units require transaction review"),
        ("invalid_price_flag", "data_error_candidate", "Non-positive unit price"),
        ("revenue_mismatch_flag", "reconciliation_issue", "Revenue does not reconcile to units times price"),
    ]:
        if flag in out:
            mask = out[flag].fillna(False).astype(bool)
            out.loc[mask, "Anomaly_Type"] = label
            out.loc[mask, "Anomaly_Reason"] = reason

    if "Demand_Observed" in out:
        out = out.sort_values(["SKU_ID", "Region", "Date"]).copy()
        grouped = out.groupby(["SKU_ID", "Region"])["Demand_Observed"]
        med = grouped.transform(lambda s: s.shift(1).rolling(12, min_periods=6).median())
        mad = grouped.transform(lambda s: (s - s.shift(1).rolling(12, min_periods=6).median()).abs()
                                .shift(1).rolling(12, min_periods=6).median())
        score = (out["Demand_Observed"] - med).abs() / (1.4826 * mad.replace(0, np.nan))
        mask = score > 5
        out.loc[mask, "Anomaly_Type"] = "demand_spike_candidate"
        out.loc[mask, "Anomaly_Reason"] = "Robust rolling deviation; review known events and customer orders"
    return out
