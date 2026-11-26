import numpy as np

def seasonal_naive(history, horizon, season=12):
    x = np.asarray(history, dtype=float)
    if len(x) == 0:
        return np.zeros(horizon)
    if len(x) >= season:
        pattern = x[-season:]
    else:
        pattern = np.repeat(np.mean(x), season)
    return np.resize(pattern, horizon).astype(float)

def croston_sba(history, horizon, alpha=0.1):
    x = np.asarray(history, dtype=float)
    x = np.maximum(x, 0)
    nz_idx = np.flatnonzero(x > 0)
    if len(nz_idx) == 0:
        return np.zeros(horizon)
    first = nz_idx[0]
    z = x[first]
    p = 1.0
    interval = 1
    for i in range(first + 1, len(x)):
        interval += 1
        if x[i] > 0:
            z = alpha * x[i] + (1 - alpha) * z
            p = alpha * interval + (1 - alpha) * p
            interval = 0
    return np.repeat(max(0.0, (1 - alpha / 2) * z / max(p, 1e-6)), horizon)
