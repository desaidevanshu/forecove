import gc
import hashlib
import json
import logging
import time

import numpy as np
import pandas as pd

from ml.cleaning.standardization import standardize_labels
from ml.config.settings import CPU_THREADS, GPU_RAM_PART, OUTPUTS, RANDOM_SEED
from ml.features.v2_features import make_v2_features, v2_feature_columns
from ml.models.v3_models import (
    LSTM_DEFAULTS,
    TREE_DEFAULTS,
    fit_v3_model,
    predict_lstm_model,
    predict_tree_model,
)
from ml.validation.rolling_origin_v2 import (
    HORIZON_MONTHS,
    INNER_VALID_MONTHS,
    ORIGINS,
    _build_recursive_features,
    _inner_split,
    _segment_labels,
)
from ml.validation.v2_metrics import macro_rmsse_by_series, regression_metrics
from ml.validation.v3_ensemble import (
    apply_segment_weights,
    apply_weights,
    average_predictions,
    optimize_segment_weights,
    optimize_weights,
)
from ml.validation.v3_metrics import residual_summary, sku_region_metrics

logger = logging.getLogger(__name__)
MODEL_NAMES = ("CatBoost", "LightGBM", "XGBoost", "LSTM")
ENSEMBLE_NAMES = ("SimpleAverage", "WeightedAverage", "SegmentAwareEnsemble")
V3_ROOT = OUTPUTS / "experiments" / "ml_engine_v3"


def _release_model_memory(name):
    gc.collect()
    if name == "LSTM":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            return


def _safe_dates(history):
    out = standardize_labels(history)
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    out["Demand_Observed"] = pd.to_numeric(out["Demand_Observed"], errors="coerce")
    out = out.dropna(subset=["Date", "SKU_ID", "Region"])
    return out.sort_values(["SKU_ID", "Region", "Date"]).drop_duplicates(
        ["SKU_ID", "Region", "Date"], keep="last"
    )


def _state_from_history(history):
    state = {}
    for key, group in history.groupby(["SKU_ID", "Region"], sort=False):
        state[key] = {
            pd.Timestamp(row.Date).to_period("M").to_timestamp(): (
                float(row.Demand_Observed)
                if pd.notna(row.Demand_Observed) and float(row.Demand_Observed) >= 0
                else np.nan
            )
            for row in group.itertuples()
        }
    return state


def _segment_labels_v3(history, valid):
    labeled = _segment_labels(history, valid)
    stats = []
    for key, group in history.groupby(["SKU_ID", "Region"], sort=False):
        demand = pd.to_numeric(group["Demand_Observed"], errors="coerce").dropna()
        demand = demand[demand >= 0]
        if demand.empty:
            continue
        seasonal_strength = 0.0
        if len(demand) >= 24:
            dates = pd.to_datetime(group.loc[demand.index, "Date"], errors="coerce")
            month_means = demand.groupby(dates.dt.month).mean()
            if len(month_means) >= 8 and month_means.mean() > 0:
                seasonal_strength = float(month_means.std(ddof=0) / month_means.mean())
        stats.append({
            "SKU_ID": key[0],
            "Region": key[1],
            "mean_demand": float(demand.mean()),
            "seasonal_strength": seasonal_strength,
        })
    series = pd.DataFrame(stats)
    if series.empty:
        return labeled
    volume_cutoff = float(series["mean_demand"].quantile(0.90))
    high_volume = set(
        series.loc[series["mean_demand"] >= volume_cutoff, ["SKU_ID", "Region"]]
        .itertuples(index=False, name=None)
    )
    seasonal = set(
        series.loc[series["seasonal_strength"] >= 0.25, ["SKU_ID", "Region"]]
        .itertuples(index=False, name=None)
    )
    base_labels = {
        (row.SKU_ID, row.Region): row.Demand_Segment
        for row in labeled[["SKU_ID", "Region", "Demand_Segment"]]
        .drop_duplicates(["SKU_ID", "Region"]).itertuples(index=False)
    }
    labels = {}
    for row in series.itertuples(index=False):
        key = (row.SKU_ID, row.Region)
        base = base_labels.get(key)
        if base in {"intermittent", "volatile", "emerging", "declining"}:
            labels[key] = base
        elif key in high_volume:
            labels[key] = "high_volume"
        elif key in seasonal:
            labels[key] = "seasonal"
        else:
            labels[key] = "stable"
    labeled["Demand_Segment"] = [
        labels.get((row.SKU_ID, row.Region), row.Demand_Segment)
        for row in labeled.itertuples()
    ]
    return labeled


def _recursive_predict(name, model, metadata, history_state, valid, features):
    state = {key: values.copy() for key, values in history_state.items()}
    records = []
    ordered = valid.copy()
    ordered["Date"] = pd.to_datetime(ordered["Date"]).dt.to_period("M").dt.to_timestamp()
    for month in sorted(ordered["Date"].dropna().unique()):
        month_rows = ordered[ordered["Date"].eq(month)].copy().reset_index(drop=True)
        if name == "LSTM":
            predictions = predict_lstm_model(model, metadata, state, month_rows)
        else:
            matrix = _build_recursive_features(state, month_rows, features)
            predictions = predict_tree_model(name, model, metadata, matrix, features)
        for index, row in month_rows.iterrows():
            key = (row["SKU_ID"], row["Region"])
            date = pd.Timestamp(row["Date"])
            prediction = float(predictions[index])
            launch = pd.to_datetime(row.get("Launch_Date"), errors="coerce")
            eol = pd.to_datetime(row.get("EOL_Date"), errors="coerce")
            if pd.notna(launch) and date < launch:
                prediction = 0.0
            if pd.notna(eol) and date > eol:
                prediction = 0.0
            state.setdefault(key, {})[date] = prediction
            record = {
                "Date": date,
                "SKU_ID": row["SKU_ID"],
                "Region": row["Region"],
                "Product_Family": row.get("Product_Family", "UNKNOWN"),
                "Demand_Segment": row.get("Demand_Segment", "unknown"),
                "actual": (float(row["Demand_Observed"])
                           if pd.notna(row.get("Demand_Observed")) else np.nan),
                "prediction": prediction,
            }
            if "_row_order" in row:
                record["_row_order"] = row["_row_order"]
            records.append(record)
    return pd.DataFrame(records)


def _score_predictions(predictions, history, origin, model_name, best_iteration,
                      training_seconds, inference_seconds, training_metrics):
    metrics = regression_metrics(predictions["actual"], predictions["prediction"])
    metrics["RMSSE"] = macro_rmsse_by_series(predictions, history)
    train_wape = training_metrics.get("WAPE_pct", np.nan)
    metrics.update({
        "fold_origin": origin,
        "horizon_months": HORIZON_MONTHS,
        "model": model_name,
        "best_iteration": best_iteration,
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "train_WAPE_pct": train_wape,
        "train_MAE": training_metrics.get("MAE", np.nan),
        "train_RMSE": training_metrics.get("RMSE", np.nan),
        "generalization_gap_WAPE_pct": metrics["WAPE_pct"] - train_wape,
        "overfit_warning": bool(
            np.isfinite(metrics["WAPE_pct"]) and np.isfinite(train_wape)
            and metrics["WAPE_pct"] - train_wape > 25
        ),
    })
    return metrics


def _inner_calibration(train_history, features, device, origin):
    inner_train, inner_valid = _inner_split(train_history)
    if inner_train.empty or inner_valid.empty:
        raise RuntimeError(f"Insufficient chronological inner split for fold {origin}.")
    inner_start = inner_valid["Date"].min()
    inner_train_raw = train_history[train_history["Date"] < inner_start].copy()
    inner_valid_raw = train_history[
        (train_history["Date"] >= inner_start)
        & (train_history["Date"].isin(inner_valid["Date"]))
    ].copy()
    inner_valid_raw = inner_valid_raw[
        pd.to_numeric(inner_valid_raw["Demand_Observed"], errors="coerce").ge(0)
    ].copy()
    inner_valid_raw = _segment_labels_v3(inner_train_raw, inner_valid_raw)

    predictions, iterations, tuning_rows = {}, {}, []
    for name in MODEL_NAMES:
        print(f"[V3] {origin} inner validation: fitting {name}")
        if name == "LSTM":
            fit_train, fit_valid = inner_train_raw, inner_valid_raw
            params = LSTM_DEFAULTS
        else:
            fit_train, fit_valid = inner_train, inner_valid
            params = TREE_DEFAULTS[name]
        started = time.perf_counter()
        model, metadata = fit_v3_model(
            name, fit_train, features, validation_frame=fit_valid,
            params=params, device=device,
        )
        training_seconds = time.perf_counter() - started
        inner_state = _state_from_history(inner_train_raw)
        forecast_started = time.perf_counter()
        result = _recursive_predict(
            name, model, metadata, inner_state, inner_valid_raw, features,
        )
        inference_seconds = time.perf_counter() - forecast_started
        predictions[name] = result.set_index(["Date", "SKU_ID", "Region"])
        iterations[name] = int(metadata["best_iteration"])
        tuning_rows.append({
            "fold_origin": origin,
            "model": name,
            "best_iteration": iterations[name],
            "device": metadata["device"],
            "training_seconds": training_seconds,
            "recursive_validation_seconds": inference_seconds,
            "recursive_WAPE_pct": regression_metrics(
                result["actual"], result["prediction"]
            )["WAPE_pct"],
            "learning_curve_json": json.dumps(metadata.get("learning_curve", [])),
            **(TREE_DEFAULTS[name] if name in TREE_DEFAULTS else LSTM_DEFAULTS),
        })
        del model, metadata, inner_state, result
        _release_model_memory(name)

    keys = predictions[MODEL_NAMES[0]].index
    aligned = pd.DataFrame(index=keys)
    aligned["actual"] = predictions[MODEL_NAMES[0]]["actual"]
    aligned["Demand_Segment"] = predictions[MODEL_NAMES[0]]["Demand_Segment"]
    for name in MODEL_NAMES:
        aligned[name] = predictions[name]["prediction"].reindex(keys)
    if aligned[list(MODEL_NAMES)].isna().any().any():
        raise RuntimeError(f"Models produced different inner-validation rows for fold {origin}.")
    matrix = aligned[list(MODEL_NAMES)].to_numpy(dtype=np.float64)
    global_weights = optimize_weights(aligned["actual"], matrix)
    segment_weights = optimize_segment_weights(
        aligned["actual"], matrix, aligned["Demand_Segment"],
        global_weights, minimum_observations=100,
    )
    return inner_valid, iterations, global_weights, segment_weights, tuning_rows


def _training_predictions(name, model, metadata, train_history, features):
    if name == "LSTM":
        rows = train_history[pd.to_numeric(
            train_history["Demand_Observed"], errors="coerce"
        ).ge(0)].copy()
        return predict_lstm_model(model, metadata, _state_from_history(train_history), rows)
    train_features = make_v2_features(train_history)
    train_features = train_features.dropna(subset=["Demand_Observed"])
    train_features = train_features[
        pd.to_numeric(train_features["Demand_Observed"], errors="coerce").ge(0)
    ]
    return predict_tree_model(name, model, metadata, train_features, features)


def _get_importance(name, model, features, origin):
    values = getattr(model, "feature_importances_", None)
    if values is None or len(values) != len(features):
        return []
    return [
        {"fold_origin": origin, "model": name, "feature": feature,
         "importance": float(value)}
        for feature, value in zip(features, values)
    ]


def _ensemble_frame(base_frames, global_weights, segment_weights):
    first = base_frames[MODEL_NAMES[0]].copy()
    for name in MODEL_NAMES:
        first[name] = base_frames[name]["prediction"].to_numpy(dtype=np.float64)
    matrix = first[list(MODEL_NAMES)].to_numpy(dtype=np.float64)
    first["model"] = "SimpleAverage"
    first["prediction"] = average_predictions(matrix)
    simple = first.copy()

    weighted = first.copy()
    weighted["model"] = "WeightedAverage"
    weighted["prediction"] = apply_weights(matrix, global_weights)

    segment = first.copy()
    segment["model"] = "SegmentAwareEnsemble"
    segment["prediction"] = apply_segment_weights(
        matrix, segment["Demand_Segment"].to_numpy(), global_weights, segment_weights,
    )
    return [simple, weighted, segment]


def _save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _checkpoint_folder(origin):
    return V3_ROOT / "_checkpoints" / origin.replace("-", "")


def _checkpoint_fingerprint(data, device):
    settings = json.dumps({
        "device": device,
        "origins": list(ORIGINS),
        "horizon_months": HORIZON_MONTHS,
        "tree_defaults": TREE_DEFAULTS,
        "lstm_defaults": LSTM_DEFAULTS,
    }, sort_keys=True).encode("utf-8")
    values = pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes()
    return hashlib.sha256(values + settings).hexdigest()


def _load_fold_checkpoint(origin, fingerprint):
    folder = _checkpoint_folder(origin)
    marker = folder / "complete.json"
    if not marker.exists():
        return None
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    if metadata.get("fingerprint") != fingerprint:
        raise ValueError(
            f"V3 checkpoint for {origin} does not match the current data or settings. "
            "Run without --resume to start a fresh backtest."
        )
    required = [
        "fold_metrics.csv", "predictions.parquet", "segment_metrics.csv",
        "sku_region_metrics.csv", "residual_analysis.csv",
        "hyperparameter_trials.csv", "feature_importance.csv", "learning_curves.csv",
    ]
    missing = [name for name in required if not (folder / name).exists()]
    if missing:
        raise RuntimeError(f"Incomplete V3 checkpoint for {origin}: {missing}")
    return {
        "metrics": pd.read_csv(folder / "fold_metrics.csv"),
        "predictions": pd.read_parquet(folder / "predictions.parquet"),
        "segments": pd.read_csv(folder / "segment_metrics.csv"),
        "sku_regions": pd.read_csv(folder / "sku_region_metrics.csv"),
        "residuals": pd.read_csv(folder / "residual_analysis.csv"),
        "tuning": pd.read_csv(folder / "hyperparameter_trials.csv"),
        "importance": pd.read_csv(folder / "feature_importance.csv"),
        "learning_curves": pd.read_csv(folder / "learning_curves.csv"),
        "weights": metadata["weights"],
        "config": metadata["config"],
    }


def _write_fold_checkpoint(origin, fingerprint, metrics, predictions, segments,
                           sku_regions, residuals, tuning, importance,
                           learning_curves, weights, config):
    folder = _checkpoint_folder(origin)
    folder.mkdir(parents=True, exist_ok=True)
    _save_csv(pd.DataFrame(metrics), folder / "fold_metrics.csv")
    predictions.to_parquet(folder / "predictions.parquet", index=False)
    _save_csv(pd.DataFrame(segments), folder / "segment_metrics.csv")
    _save_csv(pd.concat(sku_regions, ignore_index=True), folder / "sku_region_metrics.csv")
    _save_csv(pd.concat(residuals, ignore_index=True), folder / "residual_analysis.csv")
    _save_csv(pd.DataFrame(tuning), folder / "hyperparameter_trials.csv")
    _save_csv(pd.DataFrame(importance), folder / "feature_importance.csv")
    _save_csv(pd.DataFrame(learning_curves), folder / "learning_curves.csv")
    (folder / "complete.json").write_text(json.dumps({
        "origin": origin,
        "fingerprint": fingerprint,
        "weights": weights,
        "config": config,
    }, indent=2), encoding="utf-8")


def run_ml_engine_v3(history, device="auto", resume=False):
    data = _safe_dates(history)
    all_metrics, all_predictions, all_segments, all_sku_regions = [], [], [], []
    tuning_rows, importance_rows, residual_frames, learning_curve_rows = [], [], [], []
    fold_weights = {}
    selected_config = {"models": {}}
    fingerprint = _checkpoint_fingerprint(data, device)
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    for fold_index, origin in enumerate(ORIGINS, start=1):
        if resume:
            checkpoint = _load_fold_checkpoint(origin, fingerprint)
            if checkpoint is not None:
                print(f"[V3] Resuming with completed fold {origin}")
                all_metrics.extend(checkpoint["metrics"].to_dict(orient="records"))
                all_predictions.append(checkpoint["predictions"])
                all_segments.extend(checkpoint["segments"].to_dict(orient="records"))
                all_sku_regions.append(checkpoint["sku_regions"])
                residual_frames.append(checkpoint["residuals"])
                tuning_rows.extend(checkpoint["tuning"].to_dict(orient="records"))
                importance_rows.extend(checkpoint["importance"].to_dict(orient="records"))
                learning_curve_rows.extend(
                    checkpoint["learning_curves"].to_dict(orient="records")
                )
                fold_weights[origin] = checkpoint["weights"]
                selected_config["models"][origin] = checkpoint["config"]
                continue
        cutoff = pd.Timestamp(origin)
        end = cutoff + pd.DateOffset(months=HORIZON_MONTHS)
        train_history = data[data["Date"] <= cutoff].copy()
        valid = data[(data["Date"] > cutoff) & (data["Date"] <= end)].copy()
        valid = valid[pd.to_numeric(valid["Demand_Observed"], errors="coerce").ge(0)].copy()
        if train_history.empty or valid.empty:
            logger.warning("Skipping V3 fold %s: no training or validation rows.", origin)
            continue
        print(f"[V3] Fold {fold_index}/{len(ORIGINS)} origin={origin}: "
              f"{len(train_history):,} train rows, {len(valid):,} validation rows")
        metric_start = len(all_metrics)
        prediction_start = len(all_predictions)
        segment_start = len(all_segments)
        sku_start = len(all_sku_regions)
        residual_start = len(residual_frames)
        importance_start = len(importance_rows)
        learning_curve_start = len(learning_curve_rows)
        feature_frame = make_v2_features(train_history)
        features = v2_feature_columns(feature_frame)
        inner_valid, iterations, weights, segment_weights, trials = _inner_calibration(
            train_history, features, device, origin,
        )
        fold_weights[origin] = {
            "models": list(MODEL_NAMES),
            "global": weights.tolist(),
            "segments": segment_weights,
            "inner_validation_rows": int(len(inner_valid)),
        }
        tuning_rows.extend(trials)
        for trial in trials:
            if trial.get("learning_curve_json"):
                learning_curve_rows.extend({
                    "fold_origin": origin,
                    "model": trial["model"],
                    "phase": "inner_validation",
                    **row,
                } for row in json.loads(trial["learning_curve_json"]))
        selected_config["models"][origin] = {
            name: {"params": TREE_DEFAULTS[name] if name in TREE_DEFAULTS else LSTM_DEFAULTS,
                   "best_iteration": iterations[name]}
            for name in MODEL_NAMES
        }
        config_for_fold = selected_config["models"][origin]
        fold_valid = _segment_labels_v3(train_history, valid)
        base_frames = {}
        for name in MODEL_NAMES:
            print(f"[V3] {origin} outer evaluation: fitting {name}")
            fit_rows = (train_history if name == "LSTM" else feature_frame.dropna(
                subset=["Demand_Observed"]
            ))
            if name != "LSTM":
                fit_rows = fit_rows[
                    pd.to_numeric(fit_rows["Demand_Observed"], errors="coerce").ge(0)
                ]
            started = time.perf_counter()
            model, metadata = fit_v3_model(
                name, fit_rows, features,
                params=TREE_DEFAULTS[name] if name in TREE_DEFAULTS else LSTM_DEFAULTS,
                device=device, best_iteration=iterations[name],
            )
            learning_curve_rows.extend({
                "fold_origin": origin,
                "model": name,
                "phase": "outer_training",
                **row,
            } for row in metadata.get("learning_curve", []))
            training_seconds = time.perf_counter() - started
            train_pred = _training_predictions(name, model, metadata, train_history, features)
            training_metrics = regression_metrics(
                train_history.loc[
                    pd.to_numeric(train_history["Demand_Observed"], errors="coerce").ge(0),
                    "Demand_Observed",
                ],
                train_pred,
            )
            state = _state_from_history(train_history)
            forecast_started = time.perf_counter()
            forecasts = _recursive_predict(
                name, model, metadata, state, fold_valid, features,
            )
            inference_seconds = time.perf_counter() - forecast_started
            forecasts["fold_origin"] = origin
            forecasts["model"] = name
            base_frames[name] = forecasts
            all_metrics.append(_score_predictions(
                forecasts, train_history, origin, name, iterations[name],
                training_seconds, inference_seconds, training_metrics,
            ))
            importance_rows.extend(_get_importance(name, model, features, origin))
            del model, metadata, state, train_pred
            _release_model_memory(name)

        for ensemble_frame in _ensemble_frame(base_frames, weights, segment_weights):
            name = ensemble_frame["model"].iloc[0]
            ensemble_frame["fold_origin"] = origin
            actual_rows = ensemble_frame[["actual"]].copy()
            ensemble_metrics = regression_metrics(
                actual_rows["actual"], ensemble_frame["prediction"],
            )
            ensemble_metrics["RMSSE"] = macro_rmsse_by_series(
                ensemble_frame, train_history,
            )
            ensemble_metrics.update({
                "fold_origin": origin,
                "horizon_months": HORIZON_MONTHS,
                "model": name,
                "best_iteration": np.nan,
                "training_seconds": np.nan,
                "inference_seconds": np.nan,
                "train_WAPE_pct": np.nan,
                "train_MAE": np.nan,
                "train_RMSE": np.nan,
                "generalization_gap_WAPE_pct": np.nan,
                "overfit_warning": False,
            })
            all_metrics.append(ensemble_metrics)

        for name, frame in list(base_frames.items()) + [
            (f["model"].iloc[0], f) for f in _ensemble_frame(base_frames, weights, segment_weights)
        ]:
            all_predictions.append(frame)
            for dimension, column in (
                ("region", "Region"),
                ("product_family", "Product_Family"),
                ("demand_segment", "Demand_Segment"),
                ("sku", "SKU_ID"),
            ):
                grouped = frame.groupby(column, dropna=False, sort=False)
                for value, group in grouped:
                    metrics = regression_metrics(group["actual"], group["prediction"])
                    all_segments.append({
                        "fold_origin": origin, "model": name,
                        "segment_type": dimension, "segment": str(value), **metrics,
                    })
            sku_metrics = sku_region_metrics(frame)
            sku_metrics["fold_origin"] = origin
            sku_metrics["model"] = name
            all_sku_regions.append(sku_metrics)
            residual = residual_summary(frame, ["fold_origin", "model"])
            residual_frames.append(residual)
        _write_fold_checkpoint(
            origin, fingerprint,
            all_metrics[metric_start:],
            pd.concat(all_predictions[prediction_start:], ignore_index=True),
            all_segments[segment_start:],
            all_sku_regions[sku_start:],
            residual_frames[residual_start:],
            trials,
            importance_rows[importance_start:],
            learning_curve_rows[learning_curve_start:],
            fold_weights[origin],
            config_for_fold,
        )
        for frames in base_frames.values():
            del frames
        del feature_frame, train_history, valid, fold_valid, base_frames
        gc.collect()

    if not all_metrics:
        raise RuntimeError("V3 backtest produced no valid folds.")
    metrics_frame = pd.DataFrame(all_metrics)
    predictions_frame = pd.concat(all_predictions, ignore_index=True)
    segment_frame = pd.DataFrame(all_segments)
    sku_region_frame = pd.concat(all_sku_regions, ignore_index=True)
    residual_frame = pd.concat(residual_frames, ignore_index=True)
    model_comparison = metrics_frame.groupby("model")[
        ["WAPE_pct", "Bias_pct", "MAE", "RMSE", "RMSSE",
         "train_WAPE_pct", "generalization_gap_WAPE_pct",
         "training_seconds", "inference_seconds"]
    ].agg(["mean", "std"]).round(4)
    ensemble_comparison = metrics_frame[
        metrics_frame["model"].isin(ENSEMBLE_NAMES)
    ].groupby("model")[["WAPE_pct", "Bias_pct", "MAE", "RMSE", "RMSSE"]].agg(
        ["mean", "std"]
    ).round(4)
    model_comparison.columns = [
        f"{metric}_{statistic}" for metric, statistic in model_comparison.columns
    ]
    ensemble_comparison.columns = [
        f"{metric}_{statistic}" for metric, statistic in ensemble_comparison.columns
    ]
    average_weights = np.mean(
        [np.asarray(value["global"], dtype=np.float64) for value in fold_weights.values()],
        axis=0,
    )
    average_weights = average_weights / average_weights.sum()
    average_segments = {}
    all_segment_names = sorted({
        segment for value in fold_weights.values() for segment in value["segments"]
    })
    for segment in all_segment_names:
        vectors = [value["segments"][segment] for value in fold_weights.values()
                   if segment in value["segments"]]
        mean = np.mean(np.asarray(vectors, dtype=np.float64), axis=0)
        average_segments[segment] = (mean / mean.sum()).tolist()
    weights_artifact = {
        "models": list(MODEL_NAMES),
        "global": average_weights.tolist(),
        "segments": average_segments,
        "fold_calibrations": fold_weights,
        "selection_rule": "inner chronological validation only; outer folds were not used",
    }

    selected_rows = metrics_frame[
        metrics_frame["model"].isin((*MODEL_NAMES, *ENSEMBLE_NAMES))
    ]
    champion = (selected_rows.groupby("model")["WAPE_pct"].mean()
                .sort_values().index[0])
    selected_config["champion"] = champion
    selected_config["origins"] = [origin for origin in ORIGINS if origin in fold_weights]
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    _save_csv(metrics_frame, V3_ROOT / "fold_metrics.csv")
    _save_csv(model_comparison.reset_index(), V3_ROOT / "model_comparison.csv")
    _save_csv(ensemble_comparison.reset_index(), V3_ROOT / "ensemble_comparison.csv")
    _save_csv(pd.DataFrame(tuning_rows), V3_ROOT / "hyperparameter_trials.csv")
    _save_csv(segment_frame, V3_ROOT / "segment_metrics.csv")
    _save_csv(sku_region_frame, V3_ROOT / "sku_region_metrics.csv")
    _save_csv(residual_frame, V3_ROOT / "residual_analysis.csv")
    _save_csv(pd.DataFrame(importance_rows), V3_ROOT / "feature_importance.csv")
    _save_csv(pd.DataFrame(learning_curve_rows), V3_ROOT / "learning_curves.csv")
    monthly_comparison = predictions_frame.groupby(
        ["fold_origin", "model", "Date"], as_index=False, dropna=False
    ).agg(
        actual=("actual", "sum"),
        prediction=("prediction", "sum"),
        series_count=("SKU_ID", "nunique"),
    )
    _save_csv(monthly_comparison, V3_ROOT / "monthly_backtest.csv")
    try:
        predictions_frame.to_parquet(V3_ROOT / "fold_predictions.parquet", index=False)
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "Unable to write required V3 predictions Parquet artifact; install pyarrow."
        ) from exc
    (V3_ROOT / "ensemble_weights.json").write_text(
        json.dumps(weights_artifact, indent=2), encoding="utf-8"
    )
    (V3_ROOT / "selected_config.json").write_text(
        json.dumps(selected_config, indent=2), encoding="utf-8"
    )
    run_config = {
        "origins": list(ORIGINS),
        "completed_origins": selected_config["origins"],
        "horizon_months": HORIZON_MONTHS,
        "inner_validation_months": INNER_VALID_MONTHS,
        "device_requested": device,
        "cpu_threads": CPU_THREADS,
        "gpu_ram_part": GPU_RAM_PART,
        "random_seed": RANDOM_SEED,
        "model_names": list(MODEL_NAMES),
        "ensemble_names": list(ENSEMBLE_NAMES),
        "canonical_regions": sorted(data["Region"].dropna().astype(str).unique().tolist()),
        "training_rows": int(len(data)),
        "leakage_controls": [
            "fold-local history and calendar-key lag features",
            "recursive validation predictions never consume validation actuals",
            "ensemble weights calibrated only on each fold's inner chronological validation",
            "full-history demand profile and growth columns are excluded from model features",
        ],
    }
    (V3_ROOT / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    (V3_ROOT / "training_summary.json").write_text(json.dumps({
        "status": "backtest_complete",
        "champion": champion,
        "completed_folds": len(fold_weights),
        "models": list(MODEL_NAMES),
        "ensembles": list(ENSEMBLE_NAMES),
        "rows_evaluated": int(len(predictions_frame)),
    }, indent=2), encoding="utf-8")
    model_scores = selected_rows.groupby("model")["WAPE_pct"].mean().sort_values()
    (V3_ROOT / "best_model_report.json").write_text(json.dumps({
        "champion": champion,
        "selection_metric": "mean outer-fold WAPE_pct",
        "selection_value": float(
            selected_rows.loc[selected_rows["model"] == champion, "WAPE_pct"].mean()
        ),
        "evaluated_models": {str(name): float(value)
                             for name, value in model_scores.items()
                             if np.isfinite(value)},
        "outer_validation_used_for_weights": False,
    }, indent=2), encoding="utf-8")
    return metrics_frame, segment_frame, predictions_frame
