import numpy as np
import pandas as pd


MIN_SKU_REGION_OBSERVATIONS = 6


def _summarize(frame):
    actual = pd.to_numeric(frame["actual"], errors="coerce").to_numpy(dtype=np.float64)
    prediction = pd.to_numeric(frame["prediction"], errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(actual) & np.isfinite(prediction)
    actual, prediction = actual[mask], np.maximum(prediction[mask], 0.0)
    errors = prediction - actual
    volume = float(np.abs(actual).sum())
    return {
        "observations": int(len(actual)),
        "actual_demand": float(actual.sum()),
        "prediction_demand": float(prediction.sum()),
        "absolute_error": float(np.abs(errors).sum()),
        "squared_error": float(np.square(errors).sum()),
        "prediction_bias": float(errors.sum()),
        "WAPE_pct": float(100 * np.abs(errors).sum() / volume) if volume else np.nan,
        "Bias_pct": float(100 * errors.sum() / actual.sum()) if actual.sum() else np.nan,
        "MAE": float(np.abs(errors).mean()) if len(errors) else np.nan,
        "RMSE": float(np.sqrt(np.square(errors).mean())) if len(errors) else np.nan,
        "insufficient_observations": len(actual) < MIN_SKU_REGION_OBSERVATIONS,
        "zero_actual_demand": volume == 0,
    }


def grouped_demand_metrics(predictions, dimensions, minimum_observations=MIN_SKU_REGION_OBSERVATIONS):
    required = {"actual", "prediction", *dimensions}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction data is missing columns: {sorted(missing)}")
    rows = []
    for keys, group in predictions.groupby(dimensions, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics = _summarize(group)
        metrics["insufficient_observations"] = metrics["observations"] < minimum_observations
        rows.append({**dict(zip(dimensions, keys)), **metrics})
    return pd.DataFrame(rows)


def sku_region_metrics(predictions, minimum_observations=MIN_SKU_REGION_OBSERVATIONS):
    return grouped_demand_metrics(
        predictions, ["SKU_ID", "Region"], minimum_observations=minimum_observations,
    )


def residual_summary(predictions, group_columns):
    rows = []
    for keys, group in predictions.groupby(group_columns, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        residual = (pd.to_numeric(group["prediction"], errors="coerce") -
                    pd.to_numeric(group["actual"], errors="coerce")).dropna()
        if residual.empty:
            continue
        values = residual.to_numpy(dtype=np.float64)
        rows.append({
            **dict(zip(group_columns, keys)),
            "residual_mean": float(values.mean()),
            "residual_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "residual_median": float(np.median(values)),
            "residual_p05": float(np.quantile(values, 0.05)),
            "residual_p95": float(np.quantile(values, 0.95)),
            "observations": int(len(values)),
        })
    return pd.DataFrame(rows)
