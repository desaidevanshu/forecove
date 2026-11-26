import json
import os

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ml.config.settings import DATA_RAW, OUTPUTS, CLEANED, FORECASTS, ANOMALIES, METRICS
from ml.cleaning.standardization import standardize_labels
from backend.app.routes.v3 import router as v3_router

app = FastAPI(title="Forecove API", version="1.0.0",
              description="AI Demand Intelligence & Planning Control Tower")
cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)
app.include_router(v3_router)

def read_parquet(path):
    if not path.exists():
        raise HTTPException(404, f"Pipeline artifact not found: {path.name}. Run the ML pipeline first.")
    return pd.read_parquet(path)


def json_records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


@app.get("/")
def root():
    return {"application": "Forecove", "status": "operational"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/api/v1/overview")
def overview():
    hist_path = CLEANED / "reconstructed_demand.parquet"
    pred_path = FORECASTS / "final_submission.csv"
    if not hist_path.exists():
        raise HTTPException(404, "Run data cleaning first.")
    hist = read_parquet(hist_path)
    canonical_hist = standardize_labels(hist[["Region"]].drop_duplicates())
    result = {
        "historical_rows": int(len(hist)),
        "historical_demand": float(hist["Demand_Observed"].fillna(0).sum()),
        "sku_count": int(hist["SKU_ID"].nunique()),
        "region_count": int(canonical_hist["Region"].nunique()),
        "product_family_count": int(hist["Product_Family"].nunique())
            if "Product_Family" in hist else 0,
        "forecast_rows": 0,
        "forecast_demand": 0,
        "forecast_available": pred_path.exists()
    }
    if pred_path.exists():
        pred = pd.read_csv(pred_path)
        result["forecast_rows"] = int(len(pred))
        result["forecast_demand"] = int(pred["Units_Sold_Forecast"].sum())
    return result

@app.get("/api/v1/data-health")
def data_health():
    path = OUTPUTS / "reports" / "data_profile.json"
    if not path.exists():
        raise HTTPException(404, "Run profiling first.")
    import json
    return json.loads(path.read_text(encoding="utf-8"))

@app.get("/api/v1/demand")
def demand(family: str | None = None, region: str | None = None,
           sku: str | None = None, limit: int = Query(5000, le=20000)):
    df = read_parquet(CLEANED / "reconstructed_demand.parquet")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    df = df.dropna(subset=["Date"])
    forecast_path = FORECASTS / "final_submission.csv"
    if forecast_path.exists():
        forecast_dates = pd.to_datetime(
            pd.read_csv(forecast_path, usecols=["Date"])["Date"], errors="coerce"
        ).dropna()
        if not forecast_dates.empty:
            df = df[df["Date"] < forecast_dates.min()]
    if region and "Region" in df:
        region = standardize_labels(pd.DataFrame({"Region": [region]}))["Region"].iloc[0]
    for col, val in [("Product_Family", family), ("Region", region), ("SKU_ID", sku)]:
        if val and col in df:
            df = df[df[col].astype(str) == val]
    cols = [c for c in ["Date", "SKU_ID", "Region", "Product_Family",
                        "Customer_Name", "Demand_Observed", "Demand_Source"] if c in df]
    df = df.sort_values("Date").tail(limit)
    df["Date"] = df["Date"].dt.strftime("%Y-%m")
    return json_records(df[cols])

@app.get("/api/v1/anomalies")
def anomalies(limit: int = Query(1000, le=10000)):
    path = ANOMALIES / "anomaly_register.csv"
    if not path.exists():
        raise HTTPException(404, "Run cleaning/anomaly detection first.")
    df = pd.read_csv(path).tail(limit)
    return json_records(df)

@app.get("/api/v1/forecasts")
def forecasts(region: str | None = None, sku: str | None = None,
              limit: int = Query(10000, le=30000)):
    path = FORECASTS / "final_submission.csv"
    if not path.exists():
        raise HTTPException(404, "Run forecasting first.")
    df = pd.read_csv(path)
    if region:
        region = standardize_labels(pd.DataFrame({"Region": [region]}))["Region"].iloc[0]
    if region: df = df[df["Region"] == region]
    if sku: df = df[df["SKU_ID"] == sku]
    df = df.head(limit)
    return json_records(df)


@app.get("/api/v1/timeseries")
def timeseries(region: str | None = None, sku: str | None = None):
    hist = read_parquet(CLEANED / "reconstructed_demand.parquet")
    pred_path = FORECASTS / "final_submission.csv"
    pred = pd.read_csv(pred_path) if pred_path.exists() else None
    hist = standardize_labels(hist)
    if pred is not None:
        pred = standardize_labels(pred)
    hist["Date"] = pd.to_datetime(hist["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    hist = hist.dropna(subset=["Date"])
    if pred is not None:
        pred["Date"] = pd.to_datetime(pred["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
        pred = pred.dropna(subset=["Date"])
        if not pred.empty:
            # The saved forecast starts after the historical training window.
            hist = hist[hist["Date"] < pred["Date"].min()]

    price_lookup = pd.Series(dtype=float)
    if {"SKU_ID", "Region", "Unit_Price_USD"}.issubset(hist.columns):
        prices = pd.to_numeric(hist["Unit_Price_USD"], errors="coerce")
        valid_price = prices.gt(0) & prices.lt(float("inf"))
        if "invalid_price_flag" in hist.columns:
            valid_price &= ~hist["invalid_price_flag"].fillna(False).astype(bool)
        price_history = hist.loc[valid_price, ["SKU_ID", "Region", "Date"]].copy()
        price_history["Unit_Price_USD"] = prices.loc[valid_price]
        latest_prices = (
            price_history.sort_values("Date")
            .groupby(["SKU_ID", "Region"], as_index=False)
            .tail(1)
        )
        price_lookup = latest_prices.set_index(["SKU_ID", "Region"])["Unit_Price_USD"]

    if region:
        region = standardize_labels(pd.DataFrame({"Region": [region]}))["Region"].iloc[0]
    for col, val in [("Region", region), ("SKU_ID", sku)]:
        if val and col in hist:
            hist = hist[hist[col].astype(str) == val]
    hist["Revenue_USD"] = pd.to_numeric(
        hist["Revenue_USD"] if "Revenue_USD" in hist else pd.Series(index=hist.index, dtype=float),
        errors="coerce",
    )
    h = hist.groupby("Date").agg(
        historical_demand=("Demand_Observed", "sum"),
        historical_revenue=("Revenue_USD", lambda values: values.sum(min_count=1)),
    ).reset_index()
    h["Date"] = h["Date"].dt.strftime("%Y-%m")
    if pred is not None:
        if not price_lookup.empty:
            pred["forecast_revenue"] = [
                price_lookup.get((row.SKU_ID, row.Region), float("nan"))
                for row in pred[["SKU_ID", "Region"]].itertuples(index=False)
            ]
            pred["forecast_revenue"] = (
                pd.to_numeric(pred["Units_Sold_Forecast"], errors="coerce")
                * pd.to_numeric(pred["forecast_revenue"], errors="coerce")
            )
        else:
            pred["forecast_revenue"] = float("nan")
        for col, val in [("Region", region), ("SKU_ID", sku)]:
            if val:
                pred = pred[pred[col].astype(str) == val]
        f = pred.groupby("Date").agg(
            forecast_demand=("Units_Sold_Forecast", "sum"),
            forecast_revenue=("forecast_revenue", lambda values: values.sum(min_count=1)),
        ).reset_index()
        f["Date"] = f["Date"].dt.strftime("%Y-%m")
        result = h.merge(f, on="Date", how="outer")
    else:
        result = h.assign(forecast_demand=None, forecast_revenue=None)
    result = result.sort_values("Date")
    return json_records(result)

@app.get("/api/v1/forecast-confidence")
def forecast_confidence():
    path = METRICS / "forecast_intervals.csv"
    if not path.exists():
        raise HTTPException(404, "Calibrated prediction intervals are not available yet.")
    return json_records(pd.read_csv(path))

@app.get("/api/v1/macro")
def macro():
    path = CLEANED / "macro_clean.parquet"
    if path.exists():
        return json_records(read_parquet(path))
    source_path = DATA_RAW / "macro_indicators.csv"
    if not source_path.exists():
        raise HTTPException(404, "Macro indicator data is not available.")
    return json_records(pd.read_csv(source_path))

@app.get("/api/v1/procurement")
def procurement():
    path = FORECASTS / "final_submission.csv"
    if not path.exists():
        raise HTTPException(404, "Run forecasting first.")
    df = pd.read_csv(path)
    summary = df.groupby("SKU_ID", as_index=False)["Units_Sold_Forecast"].sum()
    summary = summary.sort_values("Units_Sold_Forecast", ascending=False).head(30)
    return json_records(summary)

@app.get("/api/v1/lifecycle")
def lifecycle():
    path = CLEANED / "reconstructed_demand.parquet"
    df = read_parquet(path)
    cols = [c for c in ["SKU_ID", "Product_Family", "Lifecycle_Status",
                        "Launch_Date", "EOL_Date", "Replaces_SKU"] if c in df]
    return json_records(df[cols].drop_duplicates("SKU_ID").head(1000))

class ScenarioRequest(BaseModel):
    demand_multiplier: float = 1.0

@app.post("/api/v1/scenarios/simulate")
def simulate(req: ScenarioRequest):
    if not 0 <= req.demand_multiplier <= 3:
        raise HTTPException(400, "Multiplier must be between 0 and 3.")
    path = FORECASTS / "final_submission.csv"
    if not path.exists():
        raise HTTPException(404, "Run forecasting first.")
    df = pd.read_csv(path)
    base = float(df["Units_Sold_Forecast"].sum())
    return {"baseline_units": base,
            "scenario_units": round(base * req.demand_multiplier),
            "multiplier": req.demand_multiplier,
            "note": "Sensitivity calculation, not a causal macroeconomic model."}
