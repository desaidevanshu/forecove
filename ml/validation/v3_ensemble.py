import numpy as np
from scipy.optimize import minimize


def _valid_rows(target, predictions):
    y = np.asarray(target, dtype=np.float64)
    matrix = np.asarray(predictions, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(y):
        raise ValueError("Prediction matrix must have one row per target and one column per model.")
    valid = np.isfinite(y) & np.isfinite(matrix).all(axis=1)
    return y[valid], np.maximum(matrix[valid], 0.0), valid


def optimize_weights(target, predictions, regularization=0.01):
    y, matrix, _ = _valid_rows(target, predictions)
    model_count = matrix.shape[1]
    if not len(y) or model_count < 1:
        raise ValueError("Cannot optimize ensemble weights without finite validation rows.")
    if model_count == 1:
        return np.ones(1, dtype=np.float64)
    baseline = np.full(model_count, 1.0 / model_count)
    denominator = float(np.abs(y).sum())
    if denominator <= 0:
        return baseline

    def objective(weights):
        error = np.abs(matrix @ weights - y).sum() / denominator
        stability = regularization * np.square(weights - baseline).sum()
        return float(error + stability)

    result = minimize(
        objective,
        baseline,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * model_count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 300, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Ensemble weight optimization failed: {result.message}")
    weights = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
    total = weights.sum()
    if total <= 0:
        raise RuntimeError("Ensemble optimizer returned weights with a zero sum.")
    return weights / total


def average_predictions(predictions):
    matrix = np.asarray(predictions, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Simple-average predictions must be a finite two-dimensional matrix.")
    return matrix.mean(axis=1)


def apply_weights(predictions, weights):
    matrix = np.asarray(predictions, dtype=np.float64)
    values = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(values):
        raise ValueError("Weights must match the model prediction columns.")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Ensemble weights must be finite and non-negative.")
    if not np.isclose(values.sum(), 1.0, atol=1e-8):
        raise ValueError("Ensemble weights must sum to one.")
    return np.maximum(matrix @ values, 0.0)


def optimize_segment_weights(target, predictions, segments, global_weights,
                             minimum_observations=100):
    y = np.asarray(target, dtype=np.float64)
    matrix = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(segments, dtype=object)
    if matrix.ndim != 2 or matrix.shape[0] != len(y) or len(labels) != len(y):
        raise ValueError("Targets, predictions and segment labels must have equal row counts.")
    result = {}
    for label in sorted({str(value) for value in labels if value is not None}):
        mask = np.asarray([str(value) == label for value in labels])
        mask &= np.isfinite(y) & np.isfinite(matrix).all(axis=1)
        if int(mask.sum()) < minimum_observations:
            result[label] = np.asarray(global_weights, dtype=np.float64).tolist()
        else:
            result[label] = optimize_weights(y[mask], matrix[mask]).tolist()
    return result


def apply_segment_weights(predictions, segments, global_weights, segment_weights):
    matrix = np.asarray(predictions, dtype=np.float64)
    labels = np.asarray(segments, dtype=object)
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        raise ValueError("Predictions and segment labels must have equal row counts.")
    output = np.empty(matrix.shape[0], dtype=np.float64)
    for index, label in enumerate(labels):
        weights = segment_weights.get(str(label), global_weights)
        output[index] = apply_weights(matrix[index:index + 1], weights)[0]
    return output
