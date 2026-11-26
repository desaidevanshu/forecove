import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd

from ml.features.v2_features import make_v2_features, v2_feature_columns
from ml.models.v2_models import (
    select_v2_features, prepare_catboost, prepare_lightgbm_predict,
    fit_catboost_with_early_stopping, refit_catboost,
    fit_lightgbm_with_early_stopping, refit_lightgbm,
    CAT_CANDIDATES, LGB_CANDIDATES
)
from ml.validation.v2_metrics import regression_metrics, segment_metrics, macro_rmsse_by_series
from ml.config.settings import OUTPUTS, CPU_THREADS, GPU_RAM_PART, RANDOM_SEED

ORIGINS = ["2022-10-01", "2023-04-01", "2023-10-01",
           "2024-04-01", "2024-10-01", "2025-03-01"]
HORIZON_MONTHS = 19
INNER_VALID_MONTHS = 6
V2_ROOT = OUTPUTS / "experiments" / "ml_engine_v2"
V2_ROOT.mkdir(parents=True, exist_ok=True)

def _safe_dates(df):
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    out = out.dropna(subset=["Date", "SKU_ID", "Region"])
    out["Demand_Observed"] = pd.to_numeric(out["Demand_Observed"], errors="coerce")
    return out.sort_values(["SKU_ID", "Region", "Date"])

def _history_state(train_hist):
    state = {}
    for key, group in train_hist.groupby(["SKU_ID", "Region"], sort=False):
        state[key] = {
            pd.Timestamp(row.Date): (float(row.Demand_Observed)
                if pd.notna(row.Demand_Observed) and float(row.Demand_Observed) >= 0 else np.nan)
            for row in group.itertuples()
        }
    return state

def _build_recursive_features(state, rows, features):
    records = []
    for row in rows.to_dict(orient="records"):
        dt = pd.Timestamp(row["Date"]).to_period("M").to_timestamp()
        key = (row["SKU_ID"], row["Region"])
        hist = state.get(key, {})
        f = dict(row)
        f["Year"], f["Month"], f["Quarter"] = dt.year, dt.month, dt.quarter
        f["Month_sin"] = np.sin(2 * np.pi * dt.month / 12)
        f["Month_cos"] = np.cos(2 * np.pi * dt.month / 12)
        for lag in [1, 2, 3, 6, 12, 18, 24]:
            f[f"lag_{lag}"] = hist.get((dt - pd.DateOffset(months=lag)).to_period("M").to_timestamp(), np.nan)
        for w in [3, 6, 12]:
            vals = [hist.get((dt - pd.DateOffset(months=i)).to_period("M").to_timestamp(), np.nan)
                    for i in range(1, w + 1)]
            vals = np.asarray([v for v in vals if pd.notna(v)], dtype=float)
            f[f"roll_mean_{w}"] = float(vals.mean()) if len(vals) else np.nan
            f[f"roll_std_{w}"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        records.append(f)
    X = pd.DataFrame(records)
    for c in features:
        if c not in X:
            X[c] = np.nan
    return X[features]

def _forecast_recursive(model_name, model, cats, category_levels, state, valid, features):
    output = []
    valid = valid.copy()
    valid["Date"] = pd.to_datetime(valid["Date"]).dt.to_period("M").dt.to_timestamp()
    for month in sorted(valid["Date"].dropna().unique()):
        month_rows = valid[valid["Date"].eq(month)].copy().reset_index(drop=True)
        Xraw = _build_recursive_features(state, month_rows, features)
        if model_name == "CatBoost":
            X, _ = prepare_catboost(Xraw, features)
            preds = np.asarray(model.predict(X), dtype=float)
        else:
            X = prepare_lightgbm_predict(Xraw, features, category_levels)
            preds = np.asarray(model.predict(X), dtype=float)
        preds = np.maximum(0.0, preds)
        for i, row in month_rows.iterrows():
            key = (row["SKU_ID"], row["Region"])
            dt = pd.Timestamp(row["Date"])
            pred = float(preds[i])
            # Lifecycle gates are applied only when fields exist and parse cleanly.
            launch = pd.to_datetime(row.get("Launch_Date"), errors="coerce")
            eol = pd.to_datetime(row.get("EOL_Date"), errors="coerce")
            if pd.notna(launch) and dt < launch:
                pred = 0.0
            if pd.notna(eol) and dt > eol:
                pred = 0.0
            state.setdefault(key, {})[dt] = pred
            output.append({
                "Date": dt, "SKU_ID": row["SKU_ID"], "Region": row["Region"],
                "Product_Family": row.get("Product_Family", "UNKNOWN"),
                "actual": float(row["Demand_Observed"]),
                "prediction": pred
            })
    return pd.DataFrame(output)

def _inner_split(train_hist):
    max_date = train_hist["Date"].max()
    val_start = max_date.to_period("M") - (INNER_VALID_MONTHS - 1)
    val_start = val_start.to_timestamp()
    feat = make_v2_features(train_hist)
    # Inner validation rows are the final six observed calendar months.
    tr = feat[feat["Date"] < val_start].copy()
    va = feat[feat["Date"] >= val_start].copy()
    tr = tr.dropna(subset=["Demand_Observed"])
    va = va.dropna(subset=["Demand_Observed"])
    tr = tr[tr["Demand_Observed"] >= 0]
    va = va[va["Demand_Observed"] >= 0]
    return tr, va

def _segment_labels(train_hist, valid):
    # Demand segmentation uses only data available by the fold origin.
    records = []
    for key, g in train_hist.groupby(["SKU_ID", "Region"], sort=False):
        x = pd.to_numeric(g["Demand_Observed"], errors="coerce").dropna().clip(lower=0)
        nz = x[x > 0]
        adi = len(x) / max(len(nz), 1)
        cv2 = (float((nz.std(ddof=1) / max(nz.mean(), 1e-6)) ** 2)
               if len(nz) > 1 else 0.0)
        if len(nz) < 3 or (adi >= 1.32 and cv2 >= 0.49):
            label = "intermittent"
        elif cv2 > 1.0:
            label = "volatile"
        elif len(x) >= 12 and x.tail(6).mean() > 1.35 * max(x.iloc[-12:-6].mean(), 1):
            label = "emerging"
        elif len(x) >= 12 and x.tail(6).mean() < 0.65 * max(x.iloc[-12:-6].mean(), 1):
            label = "declining"
        else:
            label = "stable_or_seasonal"
        records.append({"SKU_ID": key[0], "Region": key[1], "Demand_Segment": label})
    labels = pd.DataFrame(records)
    return valid.merge(labels, on=["SKU_ID", "Region"], how="left")

def _candidate_tuning(model_name, train_hist, inner_train, inner_valid, features, device):
    rows = []
    best = None
    best_score = np.inf
    candidates = CAT_CANDIDATES if model_name == "CatBoost" else LGB_CANDIDATES
    for idx, params in enumerate(candidates, start=1):
        try:
            if model_name == "CatBoost":
                fitted, used_device, best_iter, cats = fit_catboost_with_early_stopping(
                    inner_train, inner_valid, features, device=device, params=params)
                Xv, _ = prepare_catboost(inner_valid, features)
                pred = np.maximum(0, fitted.predict(Xv))
                used = used_device
            else:
                fitted, best_iter, cats, levels = fit_lightgbm_with_early_stopping(
                    inner_train, inner_valid, features, params=params)
                Xv = prepare_lightgbm_predict(inner_valid, features, levels)
                pred = np.maximum(0, fitted.predict(Xv))
                used = "cpu"
            m = regression_metrics(inner_valid["Demand_Observed"], pred)
            score = m["WAPE_pct"] if np.isfinite(m["WAPE_pct"]) else np.inf
            rows.append({"model": model_name, "candidate": idx, **params,
                         "best_iteration": best_iter, "device": used, **m})
            if score < best_score:
                best_score = score
                best = {"params": params, "best_iteration": best_iter, "device": used}
            del fitted
            gc.collect()
        except Exception as exc:
            rows.append({"model": model_name, "candidate": idx, **params,
                         "error": repr(exc)})
            gc.collect()
    if best is None:
        raise RuntimeError(f"All {model_name} tuning candidates failed. See tuning report.")
    return best, rows

def _fit_fold_model(model_name, train_hist, features, best_cfg, device):
    # Refit on all data available at the fold origin, using iteration count
    # selected by chronological inner validation.
    feat = make_v2_features(train_hist)
    fit_rows = feat.dropna(subset=["Demand_Observed"]).copy()
    fit_rows["Demand_Observed"] = pd.to_numeric(fit_rows["Demand_Observed"], errors="coerce")
    fit_rows = fit_rows[fit_rows["Demand_Observed"] >= 0]
    if model_name == "CatBoost":
        model, used_device, cats, fallback_error = refit_catboost(
            fit_rows, features, best_cfg["best_iteration"],
            device=device, params=best_cfg["params"])
        X_train, _ = prepare_catboost(fit_rows, features)
        train_pred = np.maximum(0.0, np.asarray(model.predict(X_train), dtype=float))
        train_metrics = regression_metrics(fit_rows["Demand_Observed"], train_pred)
        del X_train, train_pred
        return model, cats, None, used_device, len(fit_rows), fallback_error, train_metrics
    model, cats, levels = refit_lightgbm(
        fit_rows, features, best_cfg["best_iteration"], params=best_cfg["params"])
    X_train = prepare_lightgbm_predict(fit_rows, features, levels)
    train_pred = np.maximum(0.0, np.asarray(model.predict(X_train), dtype=float))
    train_metrics = regression_metrics(fit_rows["Demand_Observed"], train_pred)
    del X_train, train_pred
    return model, cats, levels, "cpu", len(fit_rows), None, train_metrics

def run_ml_engine_v2(history, device="auto", tune=True):
    df = _safe_dates(history)
    summary_rows, segment_frames, tuning_rows, prediction_frames = [], [], [], []
    chosen = {}
    # Tune on first origin only; freeze hyperparameters before evaluating later folds.
    for fold_idx, origin in enumerate(ORIGINS):
        cutoff = pd.Timestamp(origin)
        end = cutoff + pd.DateOffset(months=HORIZON_MONTHS)
        train_hist = df[df["Date"] <= cutoff].copy()
        valid = df[(df["Date"] > cutoff) & (df["Date"] <= end)].copy()
        if train_hist.empty or valid.empty:
            continue
        valid = valid[pd.to_numeric(valid["Demand_Observed"], errors="coerce").ge(0)].copy()
        if valid.empty:
            continue
        if tune and not chosen:
            inner_train, inner_valid = _inner_split(train_hist)
            if inner_train.empty or inner_valid.empty:
                raise RuntimeError(f"Insufficient chronological inner split for first fold {origin}.")
            # Feature schema is created from fold-local training history only.
            features = v2_feature_columns(make_v2_features(train_hist))
            for model_name in ["CatBoost", "LightGBM"]:
                cfg, tune_rows = _candidate_tuning(
                    model_name, train_hist, inner_train, inner_valid, features, device)
                chosen[model_name] = cfg
                tuning_rows.extend([{"fold_origin": origin, **r} for r in tune_rows])
        if not chosen and not tune:
            chosen = {
                "CatBoost": {"params": {"depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 8},
                             "best_iteration": 900, "device": device},
                "LightGBM": {"params": {"num_leaves": 15, "learning_rate": 0.04, "reg_lambda": 2.0},
                             "best_iteration": 900, "device": "cpu"}
            }
        if not chosen:
            raise RuntimeError("No tuned model configuration found.")
        features = v2_feature_columns(make_v2_features(train_hist))
        fold_valid = _segment_labels(train_hist, valid)
        for model_name in ["CatBoost", "LightGBM"]:
            cfg = chosen[model_name]
            model, cats, levels, used_device, n_fit, fallback_error, train_metrics = _fit_fold_model(
                model_name, train_hist, features, cfg, device)
            state = _history_state(train_hist)
            preds = _forecast_recursive(model_name, model, cats, levels, state,
                                        fold_valid, features)
            metrics = regression_metrics(preds["actual"], preds["prediction"])
            metrics["RMSSE"] = macro_rmsse_by_series(preds, train_hist)
            metrics.update({
                "fold_origin": origin, "horizon_months": HORIZON_MONTHS,
                "model": model_name, "device": used_device,
                "best_iteration": cfg["best_iteration"],
                "training_rows": n_fit, "features": len(features),
                "train_WAPE_pct": train_metrics["WAPE_pct"],
                "train_MAE": train_metrics["MAE"],
                "train_RMSE": train_metrics["RMSE"],
                "generalization_gap_WAPE_pct": metrics["WAPE_pct"] - train_metrics["WAPE_pct"],
                "fallback_error": fallback_error
            })
            summary_rows.append(metrics)
            seg = segment_metrics(preds, train_hist, origin, model_name)
            segment_frames.append(seg)
            preds["fold_origin"] = origin
            preds["model"] = model_name
            prediction_frames.append(preds)
            del model, preds, state
            gc.collect()
        del fold_valid, train_hist, valid
        gc.collect()

    summary = pd.DataFrame(summary_rows)
    segments = pd.concat(segment_frames, ignore_index=True) if segment_frames else pd.DataFrame()
    tuning = pd.DataFrame(tuning_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()

    # Keep every V2 artifact isolated from existing baseline outputs.
    V2_ROOT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(V2_ROOT / "fold_metrics.csv", index=False)
    segments.to_csv(V2_ROOT / "segment_metrics.csv", index=False)
    tuning.to_csv(V2_ROOT / "hyperparameter_trials.csv", index=False)
    if not predictions.empty:
        try:
            predictions.to_parquet(V2_ROOT / "fold_predictions.parquet", index=False)
        except (ImportError, ValueError):
            # CSV fallback keeps diagnostics available if a Parquet engine is absent.
            predictions.to_csv(V2_ROOT / "fold_predictions.csv.gz",
                               index=False, compression="gzip")
    aggregate = (summary.groupby("model")[["WAPE_pct", "Bias_pct", "MAE", "RMSE", "RMSSE"]]
                 .agg(["mean", "std"]).round(4))
    aggregate.to_csv(V2_ROOT / "model_comparison.csv")
    (V2_ROOT / "selected_config.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    config = {
        "origins": ORIGINS, "horizon_months": HORIZON_MONTHS,
        "inner_validation_months": INNER_VALID_MONTHS,
        "device_requested": device, "cpu_threads": CPU_THREADS,
        "gpu_ram_part": GPU_RAM_PART, "random_seed": RANDOM_SEED,
        "tuned_on_first_origin_only": True,
        "leakage_controls": [
            "fold-local historical cutoffs",
            "calendar-key shifted lags",
            "recursive predictions; validation actuals never fed back",
            "exclude full-history Demand_Profile, ADI, CV2 and recent_growth",
            "static SKU metadata only when present in row"
        ]
    }
    (V2_ROOT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return summary, segments, tuning
