import numpy as np
import pandas as pd

def classify_series(group):
    x = pd.to_numeric(group["Demand_Observed"], errors="coerce").fillna(0).clip(lower=0)
    nz = x[x > 0]
    zero_ratio = float((x == 0).mean()) if len(x) else 1.0
    adi = float(len(x) / max(len(nz), 1))
    cv2 = float((nz.std(ddof=1) / max(nz.mean(), 1e-6)) ** 2) if len(nz) > 1 else 0.0
    recent = x.tail(6).mean() if len(x) >= 6 else x.mean()
    prior = x.iloc[-12:-6].mean() if len(x) >= 12 else x.head(max(1, len(x)//2)).mean()
    growth = float((recent - prior) / max(abs(prior), 1.0))
    if len(nz) < 3:
        label = "intermittent"
    elif growth > 0.35:
        label = "emerging"
    elif growth < -0.35:
        label = "declining"
    elif adi >= 1.32 and cv2 >= 0.49:
        label = "intermittent"
    elif x.groupby(x.index % 12).mean().std() > max(x.mean() * 0.25, 1):
        label = "seasonal"
    elif cv2 > 1.0:
        label = "volatile"
    else:
        label = "stable"
    return pd.Series({"ADI": adi, "CV2": cv2, "zero_ratio": zero_ratio,
                      "recent_growth": growth, "Demand_Profile": label})

def build_demand_dna(df):
    return (df.sort_values("Date").groupby(["SKU_ID", "Region"], group_keys=False)
            .apply(classify_series).reset_index())
