import json
import logging
import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status
from pydantic import BaseModel, Field

from ml.config.settings import CLEANED, FORECASTS, ROOT
from ml.forecasting.generate_v3 import generate_requested_forecast
from ml.validation.rolling_origin_v3 import ENSEMBLE_NAMES, MODEL_NAMES, V3_ROOT
from ml.cleaning.standardization import standardize_labels

router = APIRouter(prefix="/api/v1/v3", tags=["V3 forecasting"])
logger = logging.getLogger(__name__)
_job_lock = threading.Lock()
_training_job = {
    "job_id": None,
    "status": "idle",
    "stage": None,
    "started_at": None,
    "finished_at": None,
    "return_code": None,
    "output": "",
}


class TrainingRequest(BaseModel):
    stage: str = Field(default="all", pattern="^(all|backtest|train|forecast)$")


class ForecastRequest(BaseModel):
    sku: str = Field(min_length=1, max_length=128)
    region: str = Field(min_length=1, max_length=128)
    start_month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    horizon_months: int = Field(default=19, ge=1, le=19)
    selected_model: Literal[
        "SegmentAwareEnsemble",
        "SimpleAverage",
        "WeightedAverage",
        "CatBoost",
        "LightGBM",
        "XGBoost",
        "LSTM",
    ] = "SegmentAwareEnsemble"


class ForecastRecord(BaseModel):
    sku: str
    region: str
    month: str
    forecast_quantity: float
    selected_model: str


class ForecastResult(BaseModel):
    sku: str
    region: str
    selected_model: str
    forecast_period: dict[str, str | int]
    summary: dict[str, float]
    forecasts: list[ForecastRecord]


class ForecastOptions(BaseModel):
    sku_ids: list[str]
    regions: list[str]
    sku_regions: list[dict[str, str]]
    months: list[str]
    max_horizon_months: int
    models: list[str]


def _records(frame):
    clean = frame.astype(object).where(pd.notna(frame), None)
    return clean.to_dict(orient="records")


def _read_csv(name):
    path = V3_ROOT / name
    if not path.exists():
        raise HTTPException(404, f"V3 artifact is not available yet: {name}")
    return pd.read_csv(path)


def _read_json(path):
    if not path.exists():
        raise HTTPException(404, f"V3 artifact is not available yet: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_test_keys():
    path = CLEANED / "test.parquet"
    if not path.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Cleaned forecast keys are not available. Run `python run_pipeline.py --stage clean`.",
        )
    frame = pd.read_parquet(path, columns=["Date", "SKU_ID", "Region"])
    frame = standardize_labels(frame)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if frame[["Date", "SKU_ID", "Region"]].isna().any().any():
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR,
                            "Cleaned forecast keys contain missing values.")
    return frame


@router.get("/forecast-options", response_model=ForecastOptions)
def forecast_options(sku: str | None = None, region: str | None = None):
    frame = _read_test_keys()
    if bool(sku) != bool(region):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "SKU and region must be provided together.",
        )
    pairs = (
        frame[["SKU_ID", "Region"]].astype(str).drop_duplicates()
        .sort_values(["SKU_ID", "Region"])
    )
    if sku and region:
        canonical_region = standardize_labels(
            pd.DataFrame({"Region": [region]})
        )["Region"].iloc[0]
        frame = frame[
            frame["SKU_ID"].astype(str).eq(sku.strip())
            & frame["Region"].astype(str).eq(str(canonical_region))
        ]
        if frame.empty:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"No forecast dates exist for SKU '{sku}' in region '{canonical_region}'.",
            )
    months = sorted(frame["Date"].dt.strftime("%Y-%m").unique().tolist())
    return ForecastOptions(
        sku_ids=sorted(pairs["SKU_ID"].unique().tolist()),
        regions=sorted(pairs["Region"].unique().tolist()),
        sku_regions=[
            {"sku": row.SKU_ID, "region": row.Region}
            for row in pairs.itertuples(index=False)
        ],
        months=months,
        max_horizon_months=min(19, len(months)),
        models=["SegmentAwareEnsemble", "SimpleAverage", "WeightedAverage",
                *MODEL_NAMES],
    )


@router.post(
    "/forecasts/generate",
    response_model=ForecastResult,
    status_code=status.HTTP_200_OK,
)
def generate_forecast(request: ForecastRequest):
    history_path = CLEANED / "reconstructed_demand.parquet"
    if not history_path.exists():
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "Cleaned demand history is not available. Run `python run_pipeline.py --stage clean`.",
        )
    test_keys = _read_test_keys()
    weights_path = V3_ROOT / "ensemble_weights.json"
    if request.selected_model in ENSEMBLE_NAMES and not weights_path.exists():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Saved V3 ensemble weights are missing. Run the V3 backtest first.",
        )

    canonical_region = standardize_labels(
        pd.DataFrame({"Region": [request.region]})
    )["Region"].iloc[0]
    sku = request.sku.strip()
    pair = test_keys[
        test_keys["SKU_ID"].astype(str).eq(sku)
        & test_keys["Region"].astype(str).eq(str(canonical_region))
    ]
    if pair.empty:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"No forecast data exists for SKU '{sku}' in region '{canonical_region}'.",
        )
    months = sorted(pair["Date"].unique())
    start = pd.Period(request.start_month, freq="M").to_timestamp()
    requested_months = pd.date_range(start, periods=request.horizon_months, freq="MS")
    if start not in set(months):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Start month {request.start_month} is outside this SKU-region forecast range.",
        )
    missing = [month.strftime("%Y-%m") for month in requested_months
               if month not in set(months)]
    if missing:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "The selected SKU-region does not cover every month in the requested horizon: "
            + ", ".join(missing),
        )

    try:
        history = pd.read_parquet(history_path)
        test = pd.read_parquet(CLEANED / "test.parquet")
        return generate_requested_forecast(
            history,
            test,
            sku=sku,
            region=str(canonical_region),
            start_month=request.start_month,
            horizon_months=request.horizon_months,
            selected_model=request.selected_model,
        )
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            f"Trained V3 forecast artifact is missing: {exc}",
        ) from exc
    except RuntimeError as exc:
        logger.exception("V3 forecast model failed for SKU %s, region %s", sku, canonical_region)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            f"V3 forecast generation failed: {exc}",
        ) from exc


def _run_training_job(job_id, stage):
    with _job_lock:
        if _training_job["job_id"] != job_id:
            return
        _training_job["status"] = "running"
    command = [
        sys.executable, "-m", "scripts.run_ml_v3",
        "--stage", stage, "--device", "auto",
    ]
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False,
        )
        output = (result.stdout + "\n" + result.stderr)[-8000:]
        with _job_lock:
            _training_job.update({
                "status": "completed" if result.returncode == 0 else "failed",
                "return_code": result.returncode,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "output": output,
            })
    except OSError as exc:
        with _job_lock:
            _training_job.update({
                "status": "failed",
                "return_code": None,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "output": str(exc),
            })


@router.get("/model-comparison")
def model_comparison():
    return _records(_read_csv("model_comparison.csv"))


@router.get("/ensemble-comparison")
def ensemble_comparison():
    return _records(_read_csv("ensemble_comparison.csv"))


@router.get("/ensemble-configuration")
def ensemble_configuration():
    return _read_json(V3_ROOT / "ensemble_weights.json")


@router.get("/best-model")
def best_model():
    return _read_json(V3_ROOT / "best_model_report.json")


@router.get("/regional-metrics")
def regional_metrics(model: str | None = None):
    frame = _read_csv("segment_metrics.csv")
    frame = frame[frame["segment_type"] == "region"]
    if model:
        frame = frame[frame["model"] == model]
    return _records(frame)


@router.get("/product-family-metrics")
def product_family_metrics(model: str | None = None):
    frame = _read_csv("segment_metrics.csv")
    frame = frame[frame["segment_type"] == "product_family"]
    if model:
        frame = frame[frame["model"] == model]
    return _records(frame)


@router.get("/sku-region-metrics")
def sku_region_metrics(
    sku: str | None = None,
    region: str | None = None,
    model: str | None = None,
    limit: int = Query(5000, ge=1, le=30000),
):
    frame = _read_csv("sku_region_metrics.csv")
    for column, value in (("SKU_ID", sku), ("Region", region), ("model", model)):
        if value:
            frame = frame[frame[column].astype(str) == value]
    return _records(frame.head(limit))


@router.get("/forecast-performance")
def forecast_performance(model: str | None = None):
    frame = _read_csv("fold_metrics.csv")
    if model:
        frame = frame[frame["model"] == model]
    return _records(frame)


@router.get("/monthly-backtest")
def monthly_backtest(model: str | None = None, fold_origin: str | None = None):
    frame = _read_csv("monthly_backtest.csv")
    if model:
        frame = frame[frame["model"] == model]
    if fold_origin:
        frame = frame[frame["fold_origin"] == fold_origin]
    return _records(frame)


@router.get("/forecast-trend")
def forecast_trend():
    path = FORECASTS / "final_submission.csv"
    if not path.exists():
        raise HTTPException(404, "V3 forecast has not been generated.")
    frame = pd.read_csv(path)
    trend = frame.groupby("Date", as_index=False)["Units_Sold_Forecast"].sum()
    return _records(trend)


@router.get("/diagnostics")
def model_diagnostics(model: str | None = None):
    residuals = _read_csv("residual_analysis.csv")
    importance = _read_csv("feature_importance.csv")
    learning_curves = _read_csv("learning_curves.csv")
    if model:
        residuals = residuals[residuals["model"] == model]
        importance = importance[importance["model"] == model]
        learning_curves = learning_curves[learning_curves["model"] == model]
    return {"residual_analysis": _records(residuals),
            "feature_importance": _records(importance),
            "learning_curves": _records(learning_curves)}


@router.get("/forecasts")
def v3_forecasts(
    region: str | None = None,
    sku: str | None = None,
    limit: int = Query(5000, ge=1, le=30000),
):
    path = FORECASTS / "final_submission.csv"
    if not path.exists():
        raise HTTPException(404, "V3 forecast has not been generated.")
    frame = pd.read_csv(path)
    if region:
        frame = frame[frame["Region"].astype(str) == region]
    if sku:
        frame = frame[frame["SKU_ID"].astype(str) == sku]
    return _records(frame.head(limit))


@router.get("/training-status")
def training_status():
    with _job_lock:
        return dict(_training_job)


@router.post("/train", status_code=202)
def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):
    if os.getenv("VERCEL") == "1":
        raise HTTPException(
            status.HTTP_501_NOT_IMPLEMENTED,
            "V3 training is disabled on Vercel. Train locally, then deploy the saved artifacts.",
        )
    with _job_lock:
        if _training_job["status"] in {"queued", "running"}:
            raise HTTPException(409, "A V3 training job is already running.")
        job_id = str(uuid.uuid4())
        _training_job.update({
            "job_id": job_id,
            "status": "queued",
            "stage": request.stage,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "return_code": None,
            "output": "",
        })
    background_tasks.add_task(_run_training_job, job_id, request.stage)
    return {"job_id": job_id, "status": "queued", "stage": request.stage}
