import numpy as np
import pandas as pd

def regression_metrics(y_true, y_pred, insample=None, seasonal_period=12):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.maximum(0.0, np.asarray(y_pred, dtype=np.float64))
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if not len(y):
        return {"WAPE_pct": np.nan, "Bias_pct": np.nan, "MAE": np.nan,
                "RMSE": np.nan, "RMSSE": np.nan, "rows": 0}
    err = p - y
    denom = np.abs(y).sum()
    bias_denom = y.sum()
    rmsse = np.nan
    if insample is not None:
        x = np.asarray(insample, dtype=np.float64)
        x = x[np.isfinite(x)]
        if len(x) > seasonal_period:
            scale = np.mean((x[seasonal_period:] - x[:-seasonal_period]) ** 2)
        elif len(x) > 1:
            scale = np.mean(np.diff(x) ** 2)
        else:
            scale = np.nan
        if np.isfinite(scale) and scale > 0:
            rmsse = float(np.sqrt(np.mean(err ** 2) / scale))
    return {
        "WAPE_pct": float(100.0 * np.abs(err).sum() / denom) if denom else np.nan,
        "Bias_pct": float(100.0 * err.sum() / bias_denom) if bias_denom else np.nan,
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "RMSSE": rmsse,
        "rows": int(len(y)),
    }

def segment_metrics(predictions, history, fold, model_name):
    """Metrics by region, product family, demand intermittency and SKU-region."""
    pred = predictions.copy()
    hist = history.copy()
    records = []

    def emit(frame, dimension, segment):
        if len(frame) == 0:
            return
        m = regression_metrics(frame["actual"], frame["prediction"])
        m.update({"fold_origin": fold, "model": model_name,
                  "segment_type": dimension, "segment": str(segment)})
        records.append(m)

    emit(pred, "overall", "ALL")
    if "Region" in pred:
        for value, g in pred.groupby("Region", dropna=False):
            emit(g, "region", value)
    if "Product_Family" in pred:
        for value, g in pred.groupby("Product_Family", dropna=False):
            emit(g, "product_family", value)
    if "Demand_Segment" in pred:
        for value, g in pred.groupby("Demand_Segment", dropna=False):
            emit(g, "demand_segment", value)
    for key, g in pred.groupby(["SKU_ID", "Region"], dropna=False):
        emit(g, "sku_region", f"{key[0]}|{key[1]}")
    return pd.DataFrame(records)


def macro_rmsse_by_series(predictions, history, seasonal_period=12):
    """Macro-average RMSSE; seasonal scale is computed independently per SKU-region."""
    values = []
    hist = history.copy()
    hist["Date"] = pd.to_datetime(hist["Date"]).dt.to_period("M").dt.to_timestamp()
    pred = predictions.copy()
    pred["Date"] = pd.to_datetime(pred["Date"]).dt.to_period("M").dt.to_timestamp()
    for key, pg in pred.groupby(["SKU_ID", "Region"], sort=False):
        hg = hist[(hist["SKU_ID"] == key[0]) & (hist["Region"] == key[1])]
        x = (hg.sort_values("Date")["Demand_Observed"]
             .pipe(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float))
        if len(x) > seasonal_period:
            scale = np.mean((x[seasonal_period:] - x[:-seasonal_period]) ** 2)
        elif len(x) > 1:
            scale = np.mean(np.diff(x) ** 2)
        else:
            continue
        if not np.isfinite(scale) or scale <= 0:
            continue
        err = (pg["prediction"].to_numpy(dtype=float) -
               pg["actual"].to_numpy(dtype=float))
        values.append(float(np.sqrt(np.mean(err ** 2) / scale)))
    return float(np.mean(values)) if values else np.nan
