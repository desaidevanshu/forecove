import argparse
import gc

import pandas as pd

from ml.config.settings import CLEANED
from ml.forecasting.generate_v3 import forecast_final_models, train_final_models
from ml.validation.rolling_origin_v3 import V3_ROOT, run_ml_engine_v3


def _read_artifact(name):
    path = CLEANED / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cleaned artifact: {path}. Run `python run_pipeline.py --stage clean` first."
        )
    return pd.read_parquet(path)


def run_backtest(device, resume=False):
    history = _read_artifact("reconstructed_demand.parquet")
    metrics, _, _ = run_ml_engine_v3(history, device=device, resume=resume)
    print("\nV3 fold metrics")
    print(metrics[["fold_origin", "model", "WAPE_pct", "Bias_pct", "MAE",
                   "RMSE", "RMSSE", "best_iteration"]].to_string(index=False))
    print(f"\nV3 reports saved under: {V3_ROOT}")
    del history
    gc.collect()


def run_train(device):
    history = _read_artifact("reconstructed_demand.parquet")
    result = train_final_models(history, device=device)
    print("\nV3 final models trained:")
    print(pd.DataFrame(result).to_string(index=False))
    del history
    gc.collect()


def run_forecast(device):
    history = _read_artifact("reconstructed_demand.parquet")
    test = _read_artifact("test.parquet")
    submission, _ = forecast_final_models(history, test, device=device)
    from scripts.validate_submission import validate_submission
    validate_submission()
    print(f"V3 submission written and validated: {len(submission):,} rows")
    del history, test, submission
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Forecove ML Engine V3")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument(
        "--stage", choices=["backtest", "train", "forecast", "all"],
        default="backtest",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Reuse complete V3 fold checkpoints when data and settings match.")
    args = parser.parse_args()
    if args.stage in ("backtest", "all"):
        run_backtest(args.device, resume=args.resume)
    if args.stage in ("train", "all"):
        run_train(args.device)
    if args.stage in ("forecast", "all"):
        run_forecast(args.device)


if __name__ == "__main__":
    main()
