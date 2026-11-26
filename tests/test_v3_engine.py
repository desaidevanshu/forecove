import numpy as np
import pandas as pd
import pytest
import importlib.util

from ml.cleaning.standardization import standardize_labels
from ml.models.v3_models import fit_lstm_model, fit_tree_model, predict_lstm_model, predict_tree_model
from ml.validation.rolling_origin_v3 import _recursive_predict
from ml.validation.rolling_origin_v3 import (
    _checkpoint_fingerprint,
    _load_fold_checkpoint,
    _write_fold_checkpoint,
)
from ml.validation.v3_ensemble import optimize_weights
from ml.validation.v3_metrics import sku_region_metrics


class LagPredictor:
    def predict(self, frame):
        return frame["lag_1"].to_numpy()


def test_v3_region_aliases_canonicalize_to_six_regions(caplog):
    source = pd.DataFrame({
        "Region": [
            "ME&A", "Middle East & Africa", "N. America", "North America",
            "Asia Pacific", "Europe", "India", "Latin America",
        ]
    })
    result = standardize_labels(source)
    assert set(result["Region"]) == {
        "Asia Pacific", "Europe", "India", "Latin America",
        "Middle East & Africa", "North America",
    }

    unknown = standardize_labels(pd.DataFrame({"Region": ["Unknown Territory"]}))
    assert unknown.loc[0, "Region"] == "Unknown Territory"
    assert "Unknown region values retained" in caplog.text


def test_recursive_validation_uses_predictions_not_actuals():
    history = {
        ("SKU-1", "North America"): {
            pd.Timestamp("2025-01-01"): 10.0,
        }
    }
    validation = pd.DataFrame({
        "Date": pd.to_datetime(["2025-02-01", "2025-03-01"]),
        "SKU_ID": ["SKU-1", "SKU-1"],
        "Region": ["North America", "North America"],
        "Demand_Observed": [100.0, 200.0],
    })
    result = _recursive_predict(
        "XGBoost", LagPredictor(), {"category_levels": {}},
        history, validation, ["lag_1"],
    )
    assert result["prediction"].tolist() == [10.0, 10.0]
    assert result["actual"].tolist() == [100.0, 200.0]


def test_constrained_ensemble_weights_are_nonnegative_and_sum_to_one():
    target = np.arange(1, 21, dtype=float)
    predictions = np.column_stack((target, target * 3, target * 4, target + 100))
    weights = optimize_weights(target, predictions)
    assert np.all(weights >= 0)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > 0.95


def test_sku_region_wape_uses_aggregated_error_and_volume():
    predictions = pd.DataFrame({
        "SKU_ID": ["SKU-1", "SKU-1"],
        "Region": ["India", "India"],
        "actual": [1.0, 100.0],
        "prediction": [0.0, 50.0],
    })
    result = sku_region_metrics(predictions)
    assert len(result) == 1
    assert np.isclose(result.loc[0, "WAPE_pct"], 100 * 51 / 101)
    assert result.loc[0, "observations"] == 2
    assert result.loc[0, "insufficient_observations"]


def test_completed_fold_checkpoint_can_resume_only_for_matching_data(tmp_path, monkeypatch):
    import ml.validation.rolling_origin_v3 as runner

    monkeypatch.setattr(runner, "V3_ROOT", tmp_path)
    history = pd.DataFrame({
        "Date": pd.to_datetime(["2022-01-01"]),
        "SKU_ID": ["A"],
        "Region": ["India"],
        "Demand_Observed": [3.0],
    })
    fingerprint = _checkpoint_fingerprint(history, "cpu")
    predictions = pd.DataFrame({
        "Date": pd.to_datetime(["2022-02-01"]),
        "SKU_ID": ["A"],
        "Region": ["India"],
        "actual": [4.0],
        "prediction": [3.5],
    })
    rows = [{"model": "CatBoost", "WAPE_pct": 12.5}]
    _write_fold_checkpoint(
        "2022-10-01", fingerprint, rows, predictions, rows, [pd.DataFrame(rows)],
        [pd.DataFrame(rows)], rows, rows, rows,
        {"global": [1.0]}, {"CatBoost": {"best_iteration": 4}},
    )
    restored = _load_fold_checkpoint("2022-10-01", fingerprint)
    assert restored["metrics"].loc[0, "WAPE_pct"] == 12.5
    with pytest.raises(ValueError, match="does not match"):
        _load_fold_checkpoint("2022-10-01", "different-data")


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="xgboost is optional until installed")
def test_xgboost_fits_and_predicts_with_unknown_categories():
    train = pd.DataFrame({
        "SKU_ID": ["A", "B", "A", "B", "A", "B"],
        "Region": ["India"] * 6,
        "lag_1": [1, 2, 3, 4, 5, 6],
        "Month": [1, 2, 3, 4, 5, 6],
        "Demand_Observed": [2, 4, 6, 8, 10, 12],
    })
    valid = train.iloc[-2:].copy()
    model, metadata = fit_tree_model(
        "XGBoost", train.iloc[:-2], ["SKU_ID", "Region", "lag_1", "Month"],
        valid, params={"n_estimators": 8, "max_depth": 2},
    )
    prediction = predict_tree_model(
        "XGBoost", model, metadata,
        pd.DataFrame({"SKU_ID": ["new"], "Region": ["India"], "lag_1": [7], "Month": [7]}),
        ["SKU_ID", "Region", "lag_1", "Month"],
    )
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is optional until installed")
def test_lstm_fits_and_predicts_recursively():
    dates = pd.date_range("2020-01-01", periods=20, freq="MS")
    history = pd.DataFrame({
        "Date": list(dates) * 2,
        "SKU_ID": ["A"] * len(dates) + ["B"] * len(dates),
        "Region": ["India"] * (2 * len(dates)),
        "Demand_Observed": [float(i + 1) for i in range(len(dates))] * 2,
    })
    model, metadata = fit_lstm_model(
        history, params={
            "sequence_length": 6, "batch_size": 16, "hidden_size": 8,
            "num_layers": 1, "max_epochs": 1, "patience": 1,
        },
    )
    state = {
        ("A", "India"): {date: float(index + 1) for index, date in enumerate(dates)},
        ("B", "India"): {date: float(index + 1) for index, date in enumerate(dates)},
    }
    rows = pd.DataFrame({
        "Date": pd.to_datetime(["2021-09-01"]),
        "SKU_ID": ["A"],
        "Region": ["India"],
    })
    prediction = predict_lstm_model(model, metadata, state, rows)
    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()
    assert prediction[0] >= 0
