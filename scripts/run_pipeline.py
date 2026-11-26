import argparse
import gc
import pandas as pd

from ml.ingestion.load_data import load_all
from ml.cleaning.profiling import profile_all
from ml.cleaning.standardization import standardize_labels
from ml.cleaning.deduplication import resolve_duplicate_record_ids, enforce_monthly_key
from ml.cleaning.reconciliation import reconcile_train
from ml.demand.demand_reconstruction import reconstruct_demand
from ml.anomalies.detector import detect_anomalies
from ml.demand.demand_dna import build_demand_dna
from ml.features.feature_pipeline import make_features
from ml.validation.rolling_origin import run_baseline_backtest
from ml.forecasting.generate import train_and_forecast
from ml.config.settings import CLEANED, FEATURES, ANOMALIES, METRICS

def run_profile():
    profile_all()
    print("Data profiling complete.")

def run_clean():
    data = load_all()
    train = standardize_labels(data["train"])
    # Parse authoritative month and numeric columns before aggregation.
    train["Date"] = pd.to_datetime(train["Date"].astype(str), format="%Y-%m", errors="coerce")
    for c in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        if c in train:
            train[c] = pd.to_numeric(train[c], errors="coerce")
    train = resolve_duplicate_record_ids(train)
    train = enforce_monthly_key(train)
    train = reconcile_train(train)

    stockouts = standardize_labels(data["stockouts"])
    demand = reconstruct_demand(train, stockouts)
    demand = detect_anomalies(demand)

    # Enrich from authoritative SKU master; preserve transaction values for audit.
    sku = data["sku"].drop_duplicates("SKU_ID", keep="last")
    demand = demand.merge(sku, on="SKU_ID", how="left", suffixes=("", "_master"))
    dna_input = demand[["Date", "SKU_ID", "Region", "Demand_Observed"]].copy()
    dna = build_demand_dna(dna_input)
    demand = demand.merge(dna, on=["SKU_ID", "Region"], how="left")

    demand.to_parquet(CLEANED / "reconstructed_demand.parquet", index=False)
    dna.to_parquet(CLEANED / "demand_dna.parquet", index=False)

    anomaly_cols = [c for c in ["Date", "SKU_ID", "Region", "Demand_Observed",
        "Anomaly_Type", "Anomaly_Reason", "negative_units_flag",
        "invalid_price_flag", "revenue_mismatch_flag"] if c in demand]
    demand[anomaly_cols].to_csv(ANOMALIES / "anomaly_register.csv", index=False)

    test = standardize_labels(data["test"])
    test = test.merge(sku, on="SKU_ID", how="left", suffixes=("", "_master"))
    test = test.merge(dna, on=["SKU_ID", "Region"], how="left")
    test.to_parquet(CLEANED / "test.parquet", index=False)
    del data, train, stockouts, demand, dna
    gc.collect()
    return True

def run_features():
    df = pd.read_parquet(CLEANED / "reconstructed_demand.parquet")
    feat = make_features(df)
    feat.to_parquet(FEATURES / "training_features.parquet", index=False)
    del df, feat
    gc.collect()

def run_backtest():
    df = pd.read_parquet(CLEANED / "reconstructed_demand.parquet")
    result = run_baseline_backtest(df)
    result.to_csv(METRICS / "baseline_backtest.csv", index=False)
    print(result.to_string(index=False))
    del df, result
    gc.collect()

def run_train(device):
    history = pd.read_parquet(CLEANED / "reconstructed_demand.parquet")
    from ml.features.feature_pipeline import make_features, feature_columns
    from ml.models.train_global import train_model
    feat = make_features(history)
    cols = feature_columns(feat)
    train_model(feat, cols, device=device)
    del history, feat
    gc.collect()

def run_forecast(device):
    history = pd.read_parquet(CLEANED / "reconstructed_demand.parquet")
    test = pd.read_parquet(CLEANED / "test.parquet")
    forecast, meta = train_and_forecast(history, test, device=device)
    print("Forecast rows:", len(forecast), "Model:", meta["model"])
    del history, test
    gc.collect()

def validate():
    from scripts.validate_submission import validate_submission
    validate_submission()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "profile", "clean", "features",
        "backtest", "train", "forecast", "validate"], default="all")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    args = parser.parse_args()
    if args.stage in ("all", "profile"): run_profile()
    if args.stage in ("all", "clean"): run_clean()
    if args.stage in ("all", "features"): run_features()
    if args.stage in ("all", "backtest"): run_backtest()
    if args.stage == "train": run_train(args.device)
    if args.stage in ("all", "forecast"): run_forecast(args.device)
    if args.stage in ("all", "validate"): validate()

if __name__ == "__main__":
    main()
