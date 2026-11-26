import gc
import numpy as np
import pandas as pd
from ml.config.settings import CPU_THREADS, GPU_RAM_PART, RANDOM_SEED

CAT_CANDIDATES = [
    {"depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 8},
    {"depth": 6, "learning_rate": 0.035, "l2_leaf_reg": 12},
    {"depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 10},
]
LGB_CANDIDATES = [
    {"num_leaves": 15, "learning_rate": 0.04, "reg_lambda": 2.0},
    {"num_leaves": 31, "learning_rate": 0.03, "reg_lambda": 4.0},
    {"num_leaves": 15, "learning_rate": 0.03, "reg_lambda": 5.0},
]

CATEGORICAL_CANDIDATES = [
    "SKU_ID", "Region", "Product_Family", "Business_Unit",
    "Powertrain_Application", "Size_Class",
    "Sales_Channel"
]
NUMERIC_CANDIDATES = [
    "Year", "Month", "Quarter", "Month_sin", "Month_cos",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "lag_18", "lag_24",
    "roll_mean_3", "roll_mean_6", "roll_mean_12",
    "roll_std_3", "roll_std_6", "roll_std_12"
]

def select_v2_features(frame):
    # Strict allow-list. Explicitly excludes Demand_Profile, ADI, CV2 and
    # recent_growth because the existing data-cleaning artifact calculates
    # these over the complete history and they would leak fold-future data.
    return [c for c in CATEGORICAL_CANDIDATES + NUMERIC_CANDIDATES
            if c in frame.columns]

def prepare_catboost(frame, features):
    X = frame[features].copy()
    cats = []
    for c in features:
        if c in CATEGORICAL_CANDIDATES or X[c].dtype == "object" or str(X[c].dtype) == "string":
            X[c] = X[c].fillna("UNKNOWN").astype(str)
            cats.append(c)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            X[c] = X[c].astype("float32")
    return X, cats

def prepare_lightgbm_train(frame, features):
    X = frame[features].copy()
    category_levels = {}
    cats = []
    for c in features:
        if c in CATEGORICAL_CANDIDATES or X[c].dtype == "object" or str(X[c].dtype) == "string":
            vals = X[c].fillna("UNKNOWN").astype(str)
            levels = sorted(vals.unique().tolist())
            category_levels[c] = levels
            X[c] = pd.Categorical(vals, categories=levels)
            cats.append(c)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(-1).astype("float32")
    return X, cats, category_levels

def prepare_lightgbm_predict(frame, features, category_levels):
    X = frame[features].copy()
    for c in features:
        if c in category_levels:
            X[c] = pd.Categorical(X[c].fillna("UNKNOWN").astype(str),
                                  categories=category_levels[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(-1).astype("float32")
    return X

def _fit_catboost(X, y, Xv, yv, params, device, early_stopping=100):
    from catboost import CatBoostRegressor
    cfg = dict(
        iterations=1400, loss_function="RMSE", eval_metric="RMSE",
        random_seed=RANDOM_SEED, thread_count=CPU_THREADS,
        verbose=False, allow_writing_files=False,
        od_type="Iter", od_wait=early_stopping,
        **params
    )
    if device == "gpu":
        cfg.update(task_type="GPU", devices="0", gpu_ram_part=GPU_RAM_PART,
                   border_count=64, boosting_type="Plain")
    else:
        cfg.update(task_type="CPU")
    model = CatBoostRegressor(**cfg)
    model.fit(X, y, cat_features=[i for i, c in enumerate(X.columns)
                                  if c in X.attrs.get("cat_cols", [])],
              eval_set=(Xv, yv), use_best_model=True)
    return model

def fit_catboost_with_early_stopping(train_frame, valid_frame, features, device="auto", params=None):
    X, cats = prepare_catboost(train_frame, features)
    Xv, _ = prepare_catboost(valid_frame, features)
    y = train_frame["Demand_Observed"].astype("float32").clip(lower=0)
    yv = valid_frame["Demand_Observed"].astype("float32").clip(lower=0)
    from catboost import CatBoostRegressor
    cfg = dict(iterations=1400, depth=5, learning_rate=0.04, l2_leaf_reg=8,
               loss_function="RMSE", eval_metric="RMSE",
               random_seed=RANDOM_SEED, thread_count=CPU_THREADS,
               verbose=False, allow_writing_files=False, od_type="Iter",
               od_wait=100, cat_features=cats)
    if params:
        cfg.update(params)
    actual_device = "gpu" if device in ("auto", "gpu") else "cpu"
    if actual_device == "gpu":
        cfg.update(task_type="GPU", devices="0", gpu_ram_part=GPU_RAM_PART,
                   border_count=64, boosting_type="Plain")
    else:
        cfg.update(task_type="CPU")
    try:
        model = CatBoostRegressor(**cfg)
        model.fit(X, y, eval_set=(Xv, yv), use_best_model=True)
        return model, actual_device, int(model.best_iteration_ + 1), cats
    except Exception:
        if device == "gpu":
            raise
        if actual_device == "gpu":
            gc.collect()
            cfg["task_type"] = "CPU"
            cfg.pop("devices", None)
            cfg.pop("gpu_ram_part", None)
            cfg.pop("border_count", None)
            cfg.pop("boosting_type", None)
            model = CatBoostRegressor(**cfg)
            model.fit(X, y, eval_set=(Xv, yv), use_best_model=True)
            return model, "cpu_fallback", int(model.best_iteration_ + 1), cats
        raise

def refit_catboost(train_frame, features, best_iterations, device="auto", params=None):
    from catboost import CatBoostRegressor
    X, cats = prepare_catboost(train_frame, features)
    y = train_frame["Demand_Observed"].astype("float32").clip(lower=0)
    cfg = dict(iterations=max(100, int(best_iterations)), depth=5,
               learning_rate=0.04, l2_leaf_reg=8,
               loss_function="RMSE", random_seed=RANDOM_SEED,
               thread_count=CPU_THREADS, verbose=False,
               allow_writing_files=False, cat_features=cats)
    if params:
        cfg.update(params)
    actual_device = "gpu" if device in ("auto", "gpu") else "cpu"
    if actual_device == "gpu":
        cfg.update(task_type="GPU", devices="0", gpu_ram_part=GPU_RAM_PART,
                   border_count=64, boosting_type="Plain")
    else:
        cfg.update(task_type="CPU")
    try:
        model = CatBoostRegressor(**cfg)
        model.fit(X, y)
        return model, actual_device, cats, None
    except Exception as exc:
        if device == "gpu":
            raise
        if actual_device == "gpu":
            cfg["task_type"] = "CPU"
            for k in ["devices", "gpu_ram_part", "border_count", "boosting_type"]:
                cfg.pop(k, None)
            model = CatBoostRegressor(**cfg)
            model.fit(X, y)
            return model, "cpu_fallback", cats, str(exc)
        raise

def fit_lightgbm_with_early_stopping(train_frame, valid_frame, features, params=None):
    import lightgbm as lgb
    X, cats, levels = prepare_lightgbm_train(train_frame, features)
    Xv = prepare_lightgbm_predict(valid_frame, features, levels)
    y = train_frame["Demand_Observed"].astype("float32").clip(lower=0)
    yv = valid_frame["Demand_Observed"].astype("float32").clip(lower=0)
    cfg = dict(objective="regression", n_estimators=1400,
               learning_rate=0.04, num_leaves=15, max_depth=6,
               min_child_samples=40, reg_alpha=0.5, reg_lambda=2.0,
               n_jobs=CPU_THREADS, random_state=RANDOM_SEED,
               verbosity=-1, max_bin=127, force_col_wise=True)
    if params:
        cfg.update(params)
    model = lgb.LGBMRegressor(**cfg)
    model.fit(X, y, categorical_feature=cats,
              eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(100, verbose=False),
                         lgb.log_evaluation(0)])
    return model, int(model.best_iteration_ or cfg["n_estimators"]), cats, levels

def refit_lightgbm(train_frame, features, best_iterations, params=None):
    import lightgbm as lgb
    X, cats, levels = prepare_lightgbm_train(train_frame, features)
    y = train_frame["Demand_Observed"].astype("float32").clip(lower=0)
    cfg = dict(objective="regression", n_estimators=max(100, int(best_iterations)),
               learning_rate=0.04, num_leaves=15, max_depth=6,
               min_child_samples=40, reg_alpha=0.5, reg_lambda=2.0,
               n_jobs=CPU_THREADS, random_state=RANDOM_SEED,
               verbosity=-1, max_bin=127, force_col_wise=True)
    if params:
        cfg.update(params)
    model = lgb.LGBMRegressor(**cfg)
    model.fit(X, y, categorical_feature=cats)
    return model, cats, levels
