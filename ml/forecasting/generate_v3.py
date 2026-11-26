import json
import logging

import joblib
import numpy as np
import pandas as pd

from ml.config.settings import FORECASTS, OUTPUTS
from ml.features.v2_features import make_v2_features, v2_feature_columns
from ml.models.v3_models import (
    LSTM_DEFAULTS,
    TREE_DEFAULTS,
    fit_v3_model,
    load_lstm_model,
)
from ml.validation.rolling_origin_v3 import (
    ENSEMBLE_NAMES,
    MODEL_NAMES,
    V3_ROOT,
    _recursive_predict,
    _release_model_memory,
    _safe_dates,
    _segment_labels_v3,
)
from ml.validation.v3_ensemble import (
    apply_segment_weights,
    apply_weights,
    average_predictions,
)

MODEL_ROOT = OUTPUTS / "models" / "ml_engine_v3"


def _read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"V3 artifact is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _iterations_by_model(config):
    fold_configs = config.get("models", {})
    if not fold_configs:
        raise ValueError("V3 selected_config.json contains no fold model configurations.")
    iterations = {}
    for model_name in MODEL_NAMES:
        values = [
            fold[model_name]["best_iteration"]
            for fold in fold_configs.values()
            if model_name in fold and fold[model_name].get("best_iteration")
        ]
        if not values:
            raise ValueError(f"No selected iteration count is available for {model_name}.")
        iterations[model_name] = int(np.median(values))
    return iterations


def train_final_models(history, device="auto"):
    config = _read_json(V3_ROOT / "selected_config.json")
    iterations = _iterations_by_model(config)
    history = _safe_dates(history)
    feature_frame = make_v2_features(history)
    feature_frame = feature_frame[
        pd.to_numeric(feature_frame["Demand_Observed"], errors="coerce").ge(0)
    ].copy()
    features = v2_feature_columns(feature_frame)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = []

    for name in MODEL_NAMES:
        print(f"[V3] Final fit: {name}")
        model_frame = history if name == "LSTM" else feature_frame
        params = TREE_DEFAULTS[name] if name in TREE_DEFAULTS else LSTM_DEFAULTS
        model, metadata = fit_v3_model(
            name, model_frame, features, params=params,
            device=device, best_iteration=iterations[name],
        )
        metadata["features"] = features
        metadata["training_rows"] = int(len(model_frame))
        if name == "LSTM":
            import torch
            artifact_path = MODEL_ROOT / "lstm.pt"
            torch.save({
                "state_dict": model.state_dict(),
                "metadata": metadata,
            }, artifact_path)
        else:
            artifact_path = MODEL_ROOT / f"{name.lower()}.joblib"
            joblib.dump({"model": model, "metadata": metadata}, artifact_path)
        summaries.append({
            "model": name,
            "artifact": artifact_path.name,
            "training_rows": metadata["training_rows"],
            "best_iteration": metadata["best_iteration"],
            "training_seconds": metadata["training_seconds"],
            "device": metadata["device"],
            "learning_curve": metadata.get("learning_curve", []),
        })
        del model
        _release_model_memory(name)

    (V3_ROOT / "training_summary.json").write_text(json.dumps({
        "status": "final_models_trained",
        "champion": config.get("champion"),
        "models": summaries,
    }, indent=2), encoding="utf-8")
    return summaries


def _load_model(name, device):
    artifact = MODEL_ROOT / ("lstm.pt" if name == "LSTM" else f"{name.lower()}.joblib")
    if not artifact.exists():
        raise FileNotFoundError(
            f"V3 {name} model is not trained. Run `python -m scripts.run_ml_v3 --stage train`."
        )
    if name == "LSTM":
        return load_lstm_model(artifact, device="cuda" if device == "gpu" else "cpu")
    saved = joblib.load(artifact)
    return saved["model"], saved["metadata"]


def generate_requested_forecast(history, test, sku, region, start_month,
                                horizon_months, selected_model="SegmentAwareEnsemble"):
    supported_models = (*MODEL_NAMES, *ENSEMBLE_NAMES)
    if selected_model not in supported_models:
        raise ValueError(f"Unsupported V3 forecast model: {selected_model}")
    if not 1 <= horizon_months <= 19:
        raise ValueError("Forecast horizon must be from 1 to 19 months.")

    from ml.cleaning.standardization import standardize_labels

    history = _safe_dates(history)
    test = standardize_labels(test.copy())
    test["Date"] = pd.to_datetime(test["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if test["Date"].isna().any():
        raise ValueError("Test artifact contains invalid forecast dates.")

    normalized_region = standardize_labels(pd.DataFrame({"Region": [region]}))["Region"].iloc[0]
    normalized_sku = str(sku).strip()
    requested = test[
        test["SKU_ID"].astype(str).eq(normalized_sku)
        & test["Region"].astype(str).eq(str(normalized_region))
    ].copy()
    if requested.empty:
        raise LookupError(
            f"No forecast rows exist for SKU {normalized_sku} in region {normalized_region}."
        )

    try:
        start = pd.Period(start_month, freq="M").to_timestamp()
    except (TypeError, ValueError) as exc:
        raise ValueError("start_month must use YYYY-MM format.") from exc
    requested_months = pd.date_range(start, periods=horizon_months, freq="MS")
    available_months = set(requested["Date"])
    missing_months = [date.strftime("%Y-%m") for date in requested_months
                      if date not in available_months]
    if missing_months:
        raise ValueError(
            "The requested SKU-region does not have forecast rows for every month: "
            + ", ".join(missing_months)
        )
    requested = requested[requested["Date"].isin(requested_months)].copy()
    requested = _segment_labels_v3(history, requested)
    history_state = {}
    for key, group in history.groupby(["SKU_ID", "Region"], sort=False):
        history_state[key] = {
            pd.Timestamp(row.Date).to_period("M").to_timestamp(): (
                float(row.Demand_Observed)
                if pd.notna(row.Demand_Observed) and float(row.Demand_Observed) >= 0
                else np.nan
            )
            for row in group.itertuples()
        }

    weights_artifact = None
    if selected_model in ENSEMBLE_NAMES:
        weights_path = V3_ROOT / "ensemble_weights.json"
        weights_artifact = _read_json(weights_path)

    model_names = MODEL_NAMES if selected_model in ENSEMBLE_NAMES else (selected_model,)
    predictions = {}
    for name in model_names:
        model, metadata = _load_model(name, device="cpu")
        prediction = _recursive_predict(
            name, model, metadata, history_state, requested, metadata.get("features", []),
        )
        predictions[name] = prediction
        del model
        _release_model_memory(name)

    if selected_model in MODEL_NAMES:
        forecast_rows = predictions[selected_model]
        quantities = forecast_rows["prediction"].to_numpy(dtype=np.float64)
    else:
        reference = predictions[MODEL_NAMES[0]].copy()
        matrix = np.column_stack([
            predictions[name]["prediction"].to_numpy(dtype=np.float64)
            for name in MODEL_NAMES
        ])
        if selected_model == "SimpleAverage":
            quantities = average_predictions(matrix)
        elif selected_model == "WeightedAverage":
            quantities = apply_weights(matrix, weights_artifact["global"])
        else:
            quantities = apply_segment_weights(
                matrix,
                reference["Demand_Segment"].to_numpy(),
                weights_artifact["global"],
                weights_artifact.get("segments", {}),
            )
        forecast_rows = reference

    forecast_rows = forecast_rows.sort_values("Date").reset_index(drop=True)
    quantities = np.maximum(0.0, np.asarray(quantities, dtype=np.float64))
    records = [{
        "sku": normalized_sku,
        "region": str(normalized_region),
        "month": pd.Timestamp(row.Date).strftime("%Y-%m"),
        "forecast_quantity": float(quantities[index]),
        "selected_model": selected_model,
    } for index, row in enumerate(forecast_rows.itertuples())]
    total = float(quantities.sum())
    return {
        "sku": normalized_sku,
        "region": str(normalized_region),
        "selected_model": selected_model,
        "forecast_period": {
            "start_month": requested_months[0].strftime("%Y-%m"),
            "end_month": requested_months[-1].strftime("%Y-%m"),
            "horizon_months": int(horizon_months),
        },
        "summary": {
            "total_forecast_quantity": total,
            "average_monthly_quantity": float(total / len(quantities)),
        },
        "forecasts": records,
    }


def forecast_final_models(history, test, device="auto"):
    selected = _read_json(V3_ROOT / "selected_config.json")
    weights_artifact = _read_json(V3_ROOT / "ensemble_weights.json")
    champion = selected.get("champion")
    if champion not in (*MODEL_NAMES, *ENSEMBLE_NAMES):
        raise ValueError(f"Selected V3 champion is not a supported model: {champion!r}")

    history = _safe_dates(history)
    model_test = test.copy()
    model_test["_row_order"] = np.arange(len(model_test))
    model_test = model_test.copy()
    from ml.cleaning.standardization import standardize_labels
    model_test = standardize_labels(model_test)
    model_test["Date"] = pd.to_datetime(model_test["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if model_test["Date"].isna().any():
        raise ValueError("Test data contains invalid forecast dates.")
    if model_test[["SKU_ID", "Region"]].isna().any().any():
        raise ValueError("Test data contains missing SKU_ID or Region keys.")
    model_test = _segment_labels_v3(history, model_test)
    features = v2_feature_columns(make_v2_features(history))
    history_state = {}
    for key, group in history.groupby(["SKU_ID", "Region"], sort=False):
        history_state[key] = {
            pd.Timestamp(row.Date).to_period("M").to_timestamp(): (
                float(row.Demand_Observed)
                if pd.notna(row.Demand_Observed) and float(row.Demand_Observed) >= 0
                else np.nan
            )
            for row in group.itertuples()
        }

    model_frames = {}
    for name in MODEL_NAMES:
        print(f"[V3] Forecasting with {name}")
        model, metadata = _load_model(name, device)
        result = _recursive_predict(
            name, model, metadata, history_state, model_test, features,
        )
        result["model"] = name
        model_frames[name] = result
        del model
        _release_model_memory(name)

    key_columns = ["Date", "SKU_ID", "Region", "_row_order"]
    reference = model_frames[MODEL_NAMES[0]].set_index(key_columns)
    matrix_frame = pd.DataFrame(index=reference.index)
    for name in MODEL_NAMES:
        candidate = model_frames[name].set_index(key_columns)
        if not candidate.index.equals(reference.index):
            raise RuntimeError(f"{name} produced a different test-row set.")
        matrix_frame[name] = candidate["prediction"]
    matrix = matrix_frame[list(MODEL_NAMES)].to_numpy(dtype=np.float64)
    global_weights = weights_artifact["global"]
    segment_weights = weights_artifact.get("segments", {})
    segment_labels = reference["Demand_Segment"].to_numpy()

    outputs = []
    for name in MODEL_NAMES:
        frame = model_frames[name].copy()
        outputs.append(frame)
    for ensemble_name, prediction in (
        ("SimpleAverage", average_predictions(matrix)),
        ("WeightedAverage", apply_weights(matrix, global_weights)),
        ("SegmentAwareEnsemble", apply_segment_weights(
            matrix, segment_labels, global_weights, segment_weights,
        )),
    ):
        frame = reference.reset_index()[["Date", "SKU_ID", "Region", "_row_order", "Demand_Segment"]]
        frame["actual"] = np.nan
        frame["prediction"] = prediction
        frame["model"] = ensemble_name
        outputs.append(frame)

    predictions = pd.concat(outputs, ignore_index=True)
    prediction_path = V3_ROOT / "forecast_predictions.parquet"
    try:
        predictions.to_parquet(prediction_path, index=False)
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "Unable to write V3 forecast predictions Parquet; install pyarrow."
        ) from exc

    champion_rows = predictions[predictions["model"] == champion].sort_values("_row_order")
    submission = pd.DataFrame({
        "Date": champion_rows["Date"].dt.strftime("%Y-%m"),
        "SKU_ID": champion_rows["SKU_ID"].astype(str),
        "Region": champion_rows["Region"].astype(str),
        "Units_Sold_Forecast": np.rint(champion_rows["prediction"])
            .clip(lower=0).astype("int64"),
    })
    FORECASTS.mkdir(parents=True, exist_ok=True)
    submission.to_csv(FORECASTS / "final_submission.csv", index=False)
    return submission, predictions
