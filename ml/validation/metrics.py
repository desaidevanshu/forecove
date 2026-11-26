import numpy as np

def metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.maximum(0, np.asarray(y_pred, dtype=float))
    denom = np.abs(y).sum()
    return {
        "WAPE_pct": float(100 * np.abs(y - p).sum() / denom) if denom else None,
        "Bias_pct": float(100 * (p - y).sum() / y.sum()) if y.sum() else None,
        "MAE": float(np.mean(np.abs(y - p))) if len(y) else None,
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else None,
        "rows": int(len(y))
    }
