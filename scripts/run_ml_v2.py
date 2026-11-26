import argparse
import gc
import json
import pandas as pd

from ml.config.settings import CLEANED
from ml.validation.rolling_origin_v2 import run_ml_engine_v2, V2_ROOT

def main():
    parser = argparse.ArgumentParser(description="Forecove ML Engine V2")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--no-tune", action="store_true",
                        help="Use default candidate settings; still performs early stopping per fold.")
    args = parser.parse_args()
    path = CLEANED / "reconstructed_demand.parquet"
    if not path.exists():
        raise FileNotFoundError("Run the existing cleaning stage first: python run_pipeline.py --stage clean")
    print("Loading cleaned demand artifact...")
    history = pd.read_parquet(path)
    print(f"Loaded {len(history):,} rows; starting V2 chronological backtest.")
    summary, segments, tuning = run_ml_engine_v2(
        history, device=args.device, tune=not args.no_tune)
    print("\nFOLD METRICS")
    print(summary[["fold_origin", "model", "WAPE_pct", "Bias_pct", "MAE",
                   "RMSE", "RMSSE", "best_iteration", "device"]].to_string(index=False))
    print("\nMODEL COMPARISON")
    print(summary.groupby("model")[["WAPE_pct", "Bias_pct", "MAE", "RMSE", "RMSSE"]].mean().round(3))
    print(f"\nV2 reports saved under: {V2_ROOT}")
    del history
    gc.collect()

if __name__ == "__main__":
    main()
