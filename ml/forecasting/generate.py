import json
import numpy as np
import pandas as pd
from ml.config.settings import MODELS, FORECASTS
from ml.features.feature_pipeline import make_features, feature_columns
from ml.models.train_global import train_model, prepare_X

def _predict(model, meta, X, cats):
    if meta["model"].startswith("CatBoost"):
        return np.asarray(model.predict(X), dtype=float)
    for c in cats:
        X[c] = X[c].astype("category")
    return np.asarray(model.predict(X), dtype=float)

def _month_features(history_state, month_rows, feature_names):
    rows = []
    for row in month_rows.to_dict(orient="records"):
        key = (row["SKU_ID"], row["Region"])
        series = history_state.get(key, {})
        dt = pd.Timestamp(row["Date"]).to_period("M")
        f = dict(row)
        f["Date"] = dt.to_timestamp()
        f["Year"], f["Month"], f["Quarter"] = dt.year, dt.month, dt.quarter
        f["Month_sin"] = np.sin(2 * np.pi * dt.month / 12)
        f["Month_cos"] = np.cos(2 * np.pi * dt.month / 12)
        for lag in [1, 2, 3, 6, 12, 18, 24]:
            value = series.get((dt - lag).to_timestamp(), np.nan)
            f[f"lag_{lag}"] = value
        for w in [3, 6, 12]:
            values = [series.get((dt - lag).to_timestamp(), np.nan) for lag in range(1, w + 1)]
            vals = np.asarray([v for v in values if pd.notna(v)], dtype=float)
            f[f"roll_mean_{w}"] = float(vals.mean()) if len(vals) else np.nan
            f[f"roll_std_{w}"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(f)
    frame = pd.DataFrame(rows)
    for c in feature_names:
        if c not in frame:
            frame[c] = np.nan
    return frame[feature_names]

def train_and_forecast(history, test, device="auto"):
    history = history.copy()
    test = test.copy()
    history["Date"] = pd.to_datetime(history["Date"]).dt.to_period("M").dt.to_timestamp()
    test["Date"] = pd.to_datetime(test["Date"]).dt.to_period("M").dt.to_timestamp()
    history = history.sort_values(["SKU_ID", "Region", "Date"])
    hist_feat = make_features(history)
    features = feature_columns(hist_feat)
    train_rows = hist_feat.dropna(subset=["Demand_Observed"]).copy()
    train_rows["Demand_Observed"] = pd.to_numeric(train_rows["Demand_Observed"], errors="coerce")
    train_rows = train_rows[train_rows["Demand_Observed"].ge(0)]
    model, meta = train_model(train_rows, features, device=device)

    # Date-keyed state preserves genuine missing months as NaN.
    state = {}
    for key, g in history.groupby(["SKU_ID", "Region"], sort=False):
        state[key] = {
            pd.Timestamp(r.Date).to_period("M").to_timestamp(): (
                float(r.Demand_Observed) if pd.notna(r.Demand_Observed) and r.Demand_Observed >= 0 else np.nan
            )
            for r in g.itertuples()
        }

    output = []
    for month in sorted(test["Date"].dropna().unique()):
        month_rows = test[test["Date"].eq(month)].copy().reset_index(drop=True)
        Xraw = _month_features(state, month_rows, features)
        X, cats = prepare_X(Xraw, features)
        preds = np.maximum(0, _predict(model, meta, X, cats))
        for i, row in month_rows.iterrows():
            pred = float(preds[i])
            dt = pd.Timestamp(row["Date"]).to_period("M").to_timestamp()
            launch = pd.to_datetime(row.get("Launch_Date"), errors="coerce")
            eol = pd.to_datetime(row.get("EOL_Date"), errors="coerce")
            if pd.notna(launch) and dt < launch:
                pred = 0.0
            if pd.notna(eol) and dt > eol:
                pred = 0.0
            key = (row["SKU_ID"], row["Region"])
            state.setdefault(key, {})[dt] = pred
            output.append({"Date": dt.strftime("%Y-%m"), "SKU_ID": row["SKU_ID"],
                           "Region": row["Region"],
                           "Units_Sold_Forecast": int(max(0, round(pred)))})
    forecast = pd.DataFrame(output)[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    forecast.to_csv(FORECASTS / "final_submission.csv", index=False)
    (MODELS / "forecast_model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return forecast, meta
