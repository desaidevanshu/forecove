import json

import pandas as pd

import ml.forecasting.generate_v3 as generate


def test_segment_aware_forecast_uses_saved_segment_weights(tmp_path, monkeypatch):
    history = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=24, freq="MS"),
        "SKU_ID": ["SKU-1"] * 24,
        "Region": ["North America"] * 24,
        "Demand_Observed": [float(value + 1) for value in range(24)],
    })
    test = pd.DataFrame({
        "Date": ["2026-11", "2026-12"],
        "SKU_ID": ["SKU-1", "SKU-1"],
        "Region": ["N. America", "N. America"],
    })
    weights_dir = tmp_path / "experiments"
    weights_dir.mkdir()
    (weights_dir / "ensemble_weights.json").write_text(json.dumps({
        "models": ["CatBoost", "LightGBM", "XGBoost", "LSTM"],
        "global": [0.25, 0.25, 0.25, 0.25],
        "segments": {
            "stable": [0.0, 1.0, 0.0, 0.0],
        },
    }), encoding="utf-8")
    monkeypatch.setattr(generate, "V3_ROOT", weights_dir)
    monkeypatch.setattr(
        generate, "_segment_labels_v3",
        lambda source, rows: rows.assign(Demand_Segment="stable"),
    )
    loaded_models = []
    model_values = {"CatBoost": 10.0, "LightGBM": 20.0, "XGBoost": 30.0, "LSTM": 40.0}

    def fake_load(name, device):
        loaded_models.append((name, device))
        return object(), {"features": []}

    def fake_recursive(name, model, metadata, state, rows, features):
        return pd.DataFrame({
            "Date": pd.to_datetime(rows["Date"]),
            "SKU_ID": rows["SKU_ID"],
            "Region": rows["Region"],
            "Demand_Segment": rows["Demand_Segment"],
            "prediction": [model_values[name]] * len(rows),
        })

    monkeypatch.setattr(generate, "_load_model", fake_load)
    monkeypatch.setattr(generate, "_recursive_predict", fake_recursive)
    result = generate.generate_requested_forecast(
        history, test, "SKU-1", "N. America", "2026-11", 2,
    )
    assert result["selected_model"] == "SegmentAwareEnsemble"
    assert [row["forecast_quantity"] for row in result["forecasts"]] == [20.0, 20.0]
    assert {name for name, _ in loaded_models} == set(model_values)
    assert all(device == "cpu" for _, device in loaded_models)
