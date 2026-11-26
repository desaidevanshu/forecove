import json
import joblib
import numpy as np
import pandas as pd
from ml.config.settings import MODELS, CPU_THREADS, GPU_RAM_PART, RANDOM_SEED

CAT_COLS = ["SKU_ID", "Region", "Product_Family", "Business_Unit",
            "Customer_Name", "Sales_Channel", "Demand_Profile"]

def prepare_X(df, features):
    X = df[features].copy()
    cats = []
    for c in features:
        if c in CAT_COLS or X[c].dtype == "object" or str(X[c].dtype) == "string":
            X[c] = X[c].fillna("UNKNOWN").astype(str)
            cats.append(c)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            X[c] = X[c].fillna(-1).astype("float32")
    return X, cats

def train_model(df, features, target="Demand_Observed", device="auto"):
    train = df.dropna(subset=[target]).copy()
    y = pd.to_numeric(train[target], errors="coerce").clip(lower=0).astype("float32")
    X, cats = prepare_X(train, features)
    # GPU is optional and sequential. Auto tries GPU, then CPU on failure.
    use_gpu = device in ("auto", "gpu")
    try:
        from catboost import CatBoostRegressor
        params = dict(
            iterations=1200, depth=6, learning_rate=0.04,
            loss_function="RMSE", eval_metric="RMSE",
            l2_leaf_reg=8, random_seed=RANDOM_SEED,
            thread_count=CPU_THREADS, verbose=100,
            allow_writing_files=False
        )
        if use_gpu:
            params.update(task_type="GPU", devices="0", gpu_ram_part=GPU_RAM_PART,
                          border_count=64)
        else:
            params.update(task_type="CPU")
        model = CatBoostRegressor(**params)
        model.fit(X, y, cat_features=cats)
        job_path = MODELS / "catboost_global.cbm"
        model.save_model(str(job_path))
        meta = {"model": "CatBoostRegressor", "device": "GPU" if use_gpu else "CPU",
                "features": features, "categorical_features": cats}
        (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))
        return model, meta
    except Exception as exc:
        if device == "gpu":
            raise
        print(f"CatBoost GPU/primary attempt failed; using CPU LightGBM fallback: {exc}")
        import lightgbm as lgb
        X_lgb = X.copy()
        for c in cats:
            X_lgb[c] = X_lgb[c].astype("category")
        model = lgb.LGBMRegressor(
            objective="regression", n_estimators=900, learning_rate=0.035,
            num_leaves=31, max_depth=7, min_child_samples=40,
            reg_alpha=0.5, reg_lambda=2.0, n_jobs=CPU_THREADS,
            random_state=RANDOM_SEED, verbosity=-1
        )
        model.fit(X_lgb, y, categorical_feature=cats)
        job_path = MODELS / "lightgbm_global.joblib"
        joblib.dump({"model": model, "features": features, "cats": cats}, job_path)
        meta = {"model": "LightGBMRegressor", "device": "CPU",
                "features": features, "categorical_features": cats,
                "catboost_error": str(exc)}
        (MODELS / "model_metadata.json").write_text(json.dumps(meta, indent=2))
        return model, meta
