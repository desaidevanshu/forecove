from fastapi.testclient import TestClient
import json
import pandas as pd
from backend.app import main
from backend.app.main import app
from backend.app.routes import v3

def test_health():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "healthy"


def test_forecove_branding():
    response = TestClient(app).get("/")
    assert response.json()["application"] == "Forecove"
    assert app.title == "Forecove API"


def test_v3_training_is_disabled_on_vercel(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    response = TestClient(app).post("/api/v1/v3/train", json={"stage": "all"})
    assert response.status_code == 501
    assert "disabled on Vercel" in response.json()["detail"]


def test_timeseries_excludes_historical_dates_after_forecast_start(tmp_path, monkeypatch):
    cleaned = tmp_path / "cleaned"
    forecasts = tmp_path / "forecasts"
    cleaned.mkdir()
    forecasts.mkdir()
    history = pd.DataFrame({
        "Date": pd.to_datetime(["2026-09-01", "2026-10-01", "2062-10-01"]),
        "SKU_ID": ["SKU-1"] * 3,
        "Region": ["North America"] * 3,
        "Demand_Observed": [8.0, 10.0, 1.0],
        "Unit_Price_USD": [100.0, 9999.0, 1000.0],
        "Revenue_USD": [700.0, 850.0, 1000.0],
        "invalid_price_flag": [False, True, False],
    })
    (forecasts / "final_submission.csv").write_text(
        "Date,SKU_ID,Region,Units_Sold_Forecast\n"
        "2026-11,SKU-1,North America,12\n"
        "2026-12,SKU-1,North America,14\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main, "CLEANED", cleaned)
    monkeypatch.setattr(main, "FORECASTS", forecasts)
    monkeypatch.setattr(main, "read_parquet", lambda _: history.copy())

    response = TestClient(app).get("/api/v1/timeseries")

    assert response.status_code == 200
    assert response.json() == [
        {"Date": "2026-09", "historical_demand": 8.0, "historical_revenue": 700.0,
         "forecast_demand": None, "forecast_revenue": None},
        {"Date": "2026-10", "historical_demand": 10.0, "historical_revenue": 850.0,
         "forecast_demand": None, "forecast_revenue": None},
        {"Date": "2026-11", "historical_demand": None, "historical_revenue": None,
         "forecast_demand": 12, "forecast_revenue": 1200.0},
        {"Date": "2026-12", "historical_demand": None, "historical_revenue": None,
         "forecast_demand": 14, "forecast_revenue": 1400.0},
    ]
    demand_response = TestClient(app).get("/api/v1/demand", params={"limit": 20000})
    assert demand_response.status_code == 200
    assert [row["Date"] for row in demand_response.json()] == ["2026-09", "2026-10"]


def test_v3_ensemble_configuration_endpoint(tmp_path, monkeypatch):
    (tmp_path / "ensemble_weights.json").write_text(
        '{"models":["CatBoost"],"global":[1.0],"segments":{}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(v3, "V3_ROOT", tmp_path)
    response = TestClient(app).get("/api/v1/v3/ensemble-configuration")
    assert response.status_code == 200
    assert response.json()["global"] == [1.0]


def _forecast_test_artifacts(root):
    cleaned = root / "cleaned"
    cleaned.mkdir()
    test = pd.DataFrame({
        "Date": ["2026-11", "2026-12", "2027-01"],
        "SKU_ID": ["SKU-1"] * 3,
        "Region": ["N. America"] * 3,
    })
    test.to_parquet(cleaned / "test.parquet", index=False)
    history = pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-01"]),
        "SKU_ID": ["SKU-1"],
        "Region": ["North America"],
        "Demand_Observed": [10.0],
    })
    history.to_parquet(cleaned / "reconstructed_demand.parquet", index=False)
    weights = root / "weights"
    weights.mkdir()
    (weights / "ensemble_weights.json").write_text(
        json.dumps({"models": ["CatBoost"], "global": [1.0], "segments": {}}),
        encoding="utf-8",
    )
    return cleaned, weights


def test_v3_forecast_endpoint_defaults_to_segment_aware_ensemble(tmp_path, monkeypatch):
    cleaned, weights = _forecast_test_artifacts(tmp_path)
    monkeypatch.setattr(v3, "CLEANED", cleaned)
    monkeypatch.setattr(v3, "V3_ROOT", weights)
    captured = {}

    def fake_generate(history, test, **kwargs):
        captured.update(kwargs)
        return {
            "sku": kwargs["sku"],
            "region": kwargs["region"],
            "selected_model": kwargs["selected_model"],
            "forecast_period": {
                "start_month": kwargs["start_month"],
                "end_month": "2026-12",
                "horizon_months": kwargs["horizon_months"],
            },
            "summary": {
                "total_forecast_quantity": 12.5,
                "average_monthly_quantity": 6.25,
            },
            "forecasts": [
                {"sku": kwargs["sku"], "region": kwargs["region"],
                 "month": month, "forecast_quantity": value,
                 "selected_model": kwargs["selected_model"]}
                for month, value in [("2026-11", 5.0), ("2026-12", 7.5)]
            ],
        }

    monkeypatch.setattr(v3, "generate_requested_forecast", fake_generate)
    response = TestClient(app).post("/api/v1/v3/forecasts/generate", json={
        "sku": "SKU-1",
        "region": "N. America",
        "start_month": "2026-11",
        "horizon_months": 2,
    })
    assert response.status_code == 200
    result = response.json()
    assert result["selected_model"] == "SegmentAwareEnsemble"
    assert result["forecasts"][0] == {
        "sku": "SKU-1",
        "region": "North America",
        "month": "2026-11",
        "forecast_quantity": 5.0,
        "selected_model": "SegmentAwareEnsemble",
    }
    assert captured["selected_model"] == "SegmentAwareEnsemble"
    assert captured["region"] == "North America"


def test_v3_forecast_options_include_months_and_models(tmp_path, monkeypatch):
    cleaned, _ = _forecast_test_artifacts(tmp_path)
    monkeypatch.setattr(v3, "CLEANED", cleaned)
    response = TestClient(app).get("/api/v1/v3/forecast-options")
    assert response.status_code == 200
    options = response.json()
    assert options["sku_ids"] == ["SKU-1"]
    assert options["months"] == ["2026-11", "2026-12", "2027-01"]
    assert options["models"][0] == "SegmentAwareEnsemble"


def test_v3_forecast_endpoint_rejects_missing_pair_and_bad_horizon(tmp_path, monkeypatch):
    cleaned, weights = _forecast_test_artifacts(tmp_path)
    monkeypatch.setattr(v3, "CLEANED", cleaned)
    monkeypatch.setattr(v3, "V3_ROOT", weights)
    client = TestClient(app)
    missing = client.post("/api/v1/v3/forecasts/generate", json={
        "sku": "NOT-FOUND",
        "region": "North America",
        "start_month": "2026-11",
        "horizon_months": 2,
    })
    assert missing.status_code == 404
    invalid = client.post("/api/v1/v3/forecasts/generate", json={
        "sku": "SKU-1",
        "region": "North America",
        "start_month": "2026-11",
        "horizon_months": 20,
    })
    assert invalid.status_code == 422


def test_v3_forecast_endpoint_allows_an_explicit_model_and_reports_missing_artifacts(
    tmp_path, monkeypatch,
):
    cleaned, weights = _forecast_test_artifacts(tmp_path)
    monkeypatch.setattr(v3, "CLEANED", cleaned)
    monkeypatch.setattr(v3, "V3_ROOT", weights)
    captured = {}

    def missing_model(*args, **kwargs):
        captured.update(kwargs)
        raise FileNotFoundError("xgboost.joblib")

    monkeypatch.setattr(v3, "generate_requested_forecast", missing_model)
    response = TestClient(app).post("/api/v1/v3/forecasts/generate", json={
        "sku": "SKU-1",
        "region": "North America",
        "start_month": "2026-11",
        "horizon_months": 2,
        "selected_model": "XGBoost",
    })
    assert response.status_code == 503
    assert "xgboost.joblib" in response.json()["detail"]
    assert captured["selected_model"] == "XGBoost"
