import gc
import logging
import time

import numpy as np
import pandas as pd

from ml.config.settings import (
    CPU_THREADS,
    GPU_RAM_PART,
    LSTM_BATCH_SIZE,
    LSTM_GPU_MIN_FREE_GB,
    LSTM_HIDDEN_SIZE,
    LSTM_MAX_EPOCHS,
    LSTM_PATIENCE,
    LSTM_SEQUENCE_LENGTH,
    RANDOM_SEED,
    XGBOOST_N_ESTIMATORS,
)
from ml.models.v2_models import (
    CATEGORICAL_CANDIDATES,
    fit_lightgbm_with_early_stopping,
    prepare_catboost,
    prepare_lightgbm_predict,
    prepare_lightgbm_train,
    refit_lightgbm,
)

logger = logging.getLogger(__name__)

TREE_DEFAULTS = {
    "CatBoost": {"iterations": 700, "depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 8},
    "LightGBM": {
        "n_estimators": 700,
        "num_leaves": 15, "max_depth": 6, "learning_rate": 0.04,
        "feature_fraction": 0.85, "bagging_fraction": 0.85,
        "bagging_freq": 1, "reg_alpha": 0.5, "reg_lambda": 2.0,
    },
    "XGBoost": {
        "max_depth": 5, "learning_rate": 0.04,
        "n_estimators": XGBOOST_N_ESTIMATORS,
        "subsample": 0.85, "colsample_bytree": 0.85,
        "reg_alpha": 0.2, "reg_lambda": 2.0,
    },
}
LSTM_DEFAULTS = {
    "sequence_length": LSTM_SEQUENCE_LENGTH,
    "batch_size": LSTM_BATCH_SIZE,
    "hidden_size": LSTM_HIDDEN_SIZE,
    "num_layers": 2,
    "dropout": 0.15,
    "learning_rate": 0.001,
    "max_epochs": LSTM_MAX_EPOCHS,
    "patience": LSTM_PATIENCE,
}


def _target(frame):
    return pd.to_numeric(frame["Demand_Observed"], errors="coerce").clip(lower=0).astype("float32")


def _xgb_train_matrix(frame, features):
    matrix = frame[features].copy()
    levels = {}
    for column in features:
        if column in CATEGORICAL_CANDIDATES or matrix[column].dtype == "object" or str(matrix[column].dtype) == "string":
            values = matrix[column].fillna("UNKNOWN").astype(str)
            categories = sorted(values.unique().tolist())
            levels[column] = categories
            mapping = {value: index for index, value in enumerate(categories)}
            matrix[column] = values.map(mapping).astype("float32")
        else:
            matrix[column] = (pd.to_numeric(matrix[column], errors="coerce")
                              .replace([np.inf, -np.inf], np.nan).fillna(-1).astype("float32"))
    return matrix, levels


def _xgb_predict_matrix(frame, features, levels):
    matrix = frame[features].copy()
    for column in features:
        if column in levels:
            mapping = {value: index for index, value in enumerate(levels[column])}
            values = matrix[column].fillna("UNKNOWN").astype(str)
            matrix[column] = values.map(mapping).fillna(-1).astype("float32")
        else:
            matrix[column] = (pd.to_numeric(matrix[column], errors="coerce")
                              .replace([np.inf, -np.inf], np.nan).fillna(-1).astype("float32"))
    return matrix


def fit_tree_model(name, train_frame, features, validation_frame=None,
                   params=None, device="auto", best_iteration=None):
    config = dict(TREE_DEFAULTS[name])
    if params:
        config.update(params)

    if name == "CatBoost":
        from catboost import CatBoostRegressor

        matrix, cats = prepare_catboost(train_frame, features)
        target = _target(train_frame)
        iteration_limit = int(config.pop("iterations", 700))
        model_config = {
            "iterations": int(best_iteration or iteration_limit),
            "depth": 5,
            "learning_rate": 0.04,
            "l2_leaf_reg": 8,
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "random_seed": RANDOM_SEED,
            "thread_count": CPU_THREADS,
            "verbose": False,
            "allow_writing_files": False,
            "cat_features": cats,
        }
        model_config.update(config)
        model_config["iterations"] = int(best_iteration or iteration_limit)
        requested_device = "gpu" if device in ("auto", "gpu") else "cpu"
        used_device = requested_device
        if requested_device == "gpu":
            model_config.update(task_type="GPU", devices="0", gpu_ram_part=GPU_RAM_PART,
                                border_count=64,
                                boosting_type="Plain")
        else:
            model_config["task_type"] = "CPU"
        eval_set = None
        if validation_frame is not None:
            valid_x, _ = prepare_catboost(validation_frame, features)
            eval_set = (valid_x, _target(validation_frame))
            model_config.update(od_type="Iter", od_wait=75, use_best_model=True)
        try:
            model = CatBoostRegressor(**model_config)
            model.fit(matrix, target, eval_set=eval_set)
        except Exception as exc:
            if device == "gpu":
                raise
            if used_device != "gpu":
                raise
            logger.warning("CatBoost GPU fit failed; retrying on CPU: %s", exc)
            used_device = "cpu_fallback"
            for key in ("devices", "gpu_ram_part", "border_count", "boosting_type"):
                model_config.pop(key, None)
            model_config["task_type"] = "CPU"
            model = CatBoostRegressor(**model_config)
            model.fit(matrix, target, eval_set=eval_set)
        iteration = int(model.best_iteration_ + 1) if validation_frame is not None else int(model_config["iterations"])
        return model, {"model": name, "device": used_device, "best_iteration": iteration,
                       "categorical_features": cats}

    if name == "LightGBM":
        if validation_frame is not None:
            model, iteration, cats, levels = fit_lightgbm_with_early_stopping(
                train_frame, validation_frame, features, params=config)
        else:
            config.pop("n_estimators", None)
            model, cats, levels = refit_lightgbm(
                train_frame, features, best_iteration or 900, params=config)
            iteration = int(best_iteration or 900)
        return model, {"model": name, "device": "cpu", "best_iteration": iteration,
                       "categorical_features": cats, "category_levels": levels}

    if name != "XGBoost":
        raise ValueError(f"Unknown tree model: {name}")

    from xgboost import XGBRegressor

    matrix, levels = _xgb_train_matrix(train_frame, features)
    estimator_config = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cpu",
        "n_jobs": CPU_THREADS,
        "random_state": RANDOM_SEED,
        "verbosity": 0,
        **config,
    }
    if best_iteration is not None:
        estimator_config["n_estimators"] = int(best_iteration)
    else:
        estimator_config.setdefault("early_stopping_rounds", 75)
    model = XGBRegressor(**estimator_config)
    fit_args = {"verbose": False}
    if validation_frame is not None:
        fit_args["eval_set"] = [
            (_xgb_predict_matrix(validation_frame, features, levels),
             _target(validation_frame))
        ]
    model.fit(matrix, _target(train_frame), **fit_args)
    iteration = int(getattr(model, "best_iteration", estimator_config["n_estimators"] - 1) + 1)
    return model, {"model": name, "device": "cpu", "best_iteration": iteration,
                   "category_levels": levels}


def predict_tree_model(name, model, metadata, frame, features):
    if name == "CatBoost":
        matrix, _ = prepare_catboost(frame, features)
    elif name == "LightGBM":
        matrix = prepare_lightgbm_predict(frame, features, metadata["category_levels"])
    else:
        matrix = _xgb_predict_matrix(frame, features, metadata["category_levels"])
    return np.maximum(0.0, np.asarray(model.predict(matrix), dtype=np.float64))


def _torch_components():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "The V3 LSTM requires PyTorch. Install project dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    class DemandLSTM(nn.Module):
        def __init__(self, num_series, num_regions, hidden_size, num_layers, dropout):
            super().__init__()
            self.series_embedding = nn.Embedding(num_series + 1, 16, padding_idx=0)
            self.region_embedding = nn.Embedding(num_regions + 1, 4, padding_idx=0)
            self.lstm = nn.LSTM(
                input_size=4,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size + 20, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, sequence, series_index, region_index):
            encoded, _ = self.lstm(sequence)
            context = torch.cat((
                encoded[:, -1, :],
                self.series_embedding(series_index),
                self.region_embedding(region_index),
            ), dim=1)
            return self.head(context).squeeze(1)

    return torch, DemandLSTM


def _canonical_history(frame):
    out = frame[["Date", "SKU_ID", "Region", "Demand_Observed"]].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    out["Demand_Observed"] = pd.to_numeric(out["Demand_Observed"], errors="coerce")
    out = out.dropna(subset=["Date", "SKU_ID", "Region"])
    return out.sort_values(["SKU_ID", "Region", "Date"])


def _key(row):
    return str(row["SKU_ID"]), str(row["Region"])


def _sequence_arrays(history, sequence_length, mean, scale, series_ids,
                     region_ids, require_target=True, target_keys=None):
    examples, series_index, region_index, targets = [], [], [], []
    for key, group in history.groupby(["SKU_ID", "Region"], sort=False):
        key = (str(key[0]), str(key[1]))
        group = group.drop_duplicates("Date", keep="last").sort_values("Date")
        values = {
            pd.Timestamp(row.Date): (float(row.Demand_Observed)
                if pd.notna(row.Demand_Observed) and row.Demand_Observed >= 0 else None)
            for row in group.itertuples()
        }
        for row in group.itertuples():
            target = row.Demand_Observed
            if target_keys is not None and (key[0], key[1], pd.Timestamp(row.Date)) not in target_keys:
                continue
            if require_target and (pd.isna(target) or target < 0):
                continue
            date = pd.Timestamp(row.Date)
            sequence = _history_sequence(values, date, sequence_length, mean, scale)
            if not any(sequence[:, 1] > 0):
                continue
            examples.append(sequence)
            series_index.append(series_ids.get(key, 0))
            region_index.append(region_ids.get(key[1], 0))
            if require_target:
                targets.append((np.log1p(float(target)) - mean) / scale)
    return (np.asarray(examples, dtype=np.float32),
            np.asarray(series_index, dtype=np.int64),
            np.asarray(region_index, dtype=np.int64),
            np.asarray(targets, dtype=np.float32))


def _history_sequence(values, target_date, sequence_length, mean, scale):
    records = []
    for offset in range(sequence_length, 0, -1):
        date = (target_date - pd.DateOffset(months=offset)).to_period("M").to_timestamp()
        demand = values.get(date)
        if demand is None or not np.isfinite(demand) or demand < 0:
            scaled = 0.0
            observed = 0.0
        else:
            scaled = (np.log1p(demand) - mean) / scale
            observed = 1.0
        records.append([
            scaled,
            observed,
            np.sin(2 * np.pi * date.month / 12),
            np.cos(2 * np.pi * date.month / 12),
        ])
    return np.asarray(records, dtype=np.float32)


def fit_lstm_model(train_history, validation_history=None, params=None, device="auto",
                   epochs=None):
    torch, DemandLSTM = _torch_components()
    config = dict(LSTM_DEFAULTS)
    if params:
        config.update(params)
    if epochs is not None:
        config["max_epochs"] = int(epochs)
    history = _canonical_history(train_history)
    observed = history["Demand_Observed"].dropna()
    observed = observed[observed >= 0]
    if observed.empty:
        raise ValueError("LSTM training history has no non-negative observed demand.")

    log_values = np.log1p(observed.to_numpy(dtype=np.float64))
    mean = float(log_values.mean())
    scale = float(log_values.std())
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0

    series_keys = sorted({
        (str(sku), str(region))
        for sku, region in history[["SKU_ID", "Region"]].drop_duplicates().itertuples(index=False, name=None)
    })
    regions = sorted(set(history["Region"].astype(str)))
    series_ids = {key: index + 1 for index, key in enumerate(series_keys)}
    region_ids = {region: index + 1 for index, region in enumerate(regions)}
    length = int(config["sequence_length"])
    x, sidx, ridx, y = _sequence_arrays(
        history, length, mean, scale, series_ids, region_ids)
    if not len(y):
        raise ValueError("LSTM training data does not contain enough sequential observations.")

    validation_data = None
    if validation_history is not None and not validation_history.empty:
        validation = _canonical_history(validation_history)
        combined = pd.concat([history, validation], ignore_index=True)
        combined = combined.drop_duplicates(["SKU_ID", "Region", "Date"], keep="last")
        validation_keys = set(
            (str(sku), str(region), pd.Timestamp(date))
            for sku, region, date in validation[["SKU_ID", "Region", "Date"]]
            .itertuples(index=False, name=None)
        )
        vx, vs, vr, vy = _sequence_arrays(
            combined, length, mean, scale, series_ids, region_ids,
            target_keys=validation_keys,
        )
        if len(vy):
            validation_data = (vx, vs, vr, vy)

    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested for the LSTM, but PyTorch CUDA is unavailable.")
    if device == "gpu" or (device == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            used_device = ("cuda" if free_bytes >= LSTM_GPU_MIN_FREE_GB * 1024**3
                           else "cpu")
        else:
            used_device = "cpu"
    else:
        used_device = "cpu"
    torch.set_num_threads(max(1, CPU_THREADS))
    torch.manual_seed(RANDOM_SEED)
    model = DemandLSTM(
        len(series_ids), len(region_ids), int(config["hidden_size"]),
        int(config["num_layers"]), float(config["dropout"]),
    ).to(used_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1)
    loss_function = torch.nn.HuberLoss()

    train_tensors = (
        torch.from_numpy(x), torch.from_numpy(sidx),
        torch.from_numpy(ridx), torch.from_numpy(y),
    )
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*train_tensors),
        batch_size=int(config["batch_size"]), shuffle=False,
    )
    val_tensors = None
    if validation_data is not None and len(validation_data[3]):
        val_tensors = tuple(torch.from_numpy(part) for part in validation_data)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    learning_curve = []
    patience = int(config["patience"])
    for epoch in range(int(config["max_epochs"])):
        model.train()
        train_losses = []
        for batch_x, batch_s, batch_r, batch_y in train_loader:
            batch_x = batch_x.to(used_device)
            batch_s = batch_s.to(used_device)
            batch_r = batch_r.to(used_device)
            batch_y = batch_y.to(used_device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(batch_x, batch_s, batch_r), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(train_losses))
        score = train_loss
        if val_tensors is not None:
            model.eval()
            with torch.no_grad():
                val_x, val_s, val_r, val_y = (part.to(used_device) for part in val_tensors)
                score = float(loss_function(model(val_x, val_s, val_r), val_y).cpu())
        scheduler.step(score)
        learning_curve.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": score if val_tensors is not None else None,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        if score < best_loss:
            best_loss = score
            best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    metadata = {
        "model": "LSTM",
        "device": used_device,
        "best_iteration": int(best_epoch),
        "sequence_length": length,
        "target_log_mean": mean,
        "target_log_scale": scale,
        "series_ids": series_ids,
        "region_ids": region_ids,
        "config": config,
        "learning_curve": learning_curve,
    }
    del train_loader, train_tensors, val_tensors
    gc.collect()
    if used_device == "cuda":
        torch.cuda.empty_cache()
    return model, metadata


def predict_lstm_model(model, metadata, state, month_rows):
    torch, _ = _torch_components()
    length = int(metadata["sequence_length"])
    sequences, series_indices, region_indices = [], [], []
    series_ids = metadata["series_ids"]
    region_ids = metadata["region_ids"]
    mean = float(metadata["target_log_mean"])
    scale = float(metadata["target_log_scale"])
    for row in month_rows.to_dict(orient="records"):
        key = _key(row)
        raw_key = (row["SKU_ID"], row["Region"])
        series_state = state.get(key, state.get(raw_key, {}))
        values = {
            pd.Timestamp(date).to_period("M").to_timestamp(): value
            for date, value in series_state.items()
        }
        date = pd.Timestamp(row["Date"]).to_period("M").to_timestamp()
        sequences.append(_history_sequence(values, date, length, mean, scale))
        series_indices.append(series_ids.get(key, 0))
        region_indices.append(region_ids.get(key[1], 0))

    device = next(model.parameters()).device
    predictions = []
    model.eval()
    with torch.no_grad():
        batch_size = int(metadata["config"]["batch_size"])
        for start in range(0, len(sequences), batch_size):
            end = start + batch_size
            seq = torch.from_numpy(np.asarray(sequences[start:end], dtype=np.float32)).to(device)
            sid = torch.as_tensor(series_indices[start:end], dtype=torch.long, device=device)
            rid = torch.as_tensor(region_indices[start:end], dtype=torch.long, device=device)
            pred = model(seq, sid, rid).detach().cpu().numpy()
            predictions.extend(pred.tolist())
    values = np.expm1(np.asarray(predictions, dtype=np.float64) * scale + mean)
    return np.maximum(values, 0.0)


def load_lstm_model(checkpoint, device="cpu"):
    torch, DemandLSTM = _torch_components()
    payload = torch.load(checkpoint, map_location="cpu")
    metadata = payload["metadata"]
    config = metadata["config"]
    model = DemandLSTM(
        len(metadata["series_ids"]),
        len(metadata["region_ids"]),
        int(config["hidden_size"]),
        int(config["num_layers"]),
        float(config["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    metadata["device"] = str(device)
    return model, metadata


def fit_v3_model(name, train_frame, features, validation_frame=None,
                 params=None, device="auto", best_iteration=None):
    started = time.perf_counter()
    if name == "LSTM":
        model, metadata = fit_lstm_model(
            train_frame, validation_frame, params=params, device=device,
            epochs=best_iteration,
        )
    else:
        model, metadata = fit_tree_model(
            name, train_frame, features, validation_frame=validation_frame,
            params=params, device=device, best_iteration=best_iteration,
        )
    metadata["training_seconds"] = time.perf_counter() - started
    return model, metadata
