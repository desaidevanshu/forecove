# Forecove — ML Engine V2

## Purpose
V2 runs CatBoost and LightGBM rolling-origin validation over the six existing origins and a 19-month forecast horizon. It writes to `outputs/experiments/ml_engine_v2/` and does not overwrite the original baseline files.

## Run
From the project root, with `.venv` activated:

```powershell
python scripts/run_ml_v2.py --device auto
```

Force CPU:

```powershell
python scripts/run_ml_v2.py --device cpu
```

Skip the small first-fold hyperparameter candidate search and use conservative fixed iteration counts (fast diagnostic mode; the recommended default command performs early stopping):

```powershell
python scripts/run_ml_v2.py --device auto --no-tune
```

## Reports
- `fold_metrics.csv`: one row per model and origin, including in-sample training metrics and WAPE generalisation gap as an overfit diagnostic.
- `model_comparison.csv`: mean and standard deviation across folds.
- `hyperparameter_trials.csv`: candidate settings and inner-validation results.
- `segment_metrics.csv`: overall, region, product-family, demand-segment and SKU-region metrics.
- `fold_predictions.parquet` (or `fold_predictions.csv.gz` if no Parquet engine is installed): fold-level predictions and actuals for error analysis.
- `selected_config.json`: selected candidate settings and iteration counts.
- `run_config.json`: folds, hardware settings and leakage-control record.

## Methodology and safeguards
1. Each fold trains only on records with `Date <= fold origin`.
2. Lags are calendar-key joins. A missing month remains missing; it is not silently treated as the previous month.
3. Validation forecasts are recursive. Predictions, never validation actuals, update the series state.
4. Full-history `Demand_Profile`, `ADI`, `CV2` and `recent_growth` are explicitly excluded from the V2 feature allow-list because the existing cleaning artifact computes them over the complete time series.
5. Three compact hyperparameter candidates per model family are compared on a chronological six-month inner holdout in the first usable fold. The selected settings are frozen for the remaining folds to reduce compute and selection bias.
6. Early stopping selects iteration count on the chronological inner holdout; the model is then refit on all data available at each fold origin.
7. CatBoost attempts GPU training with a conservative GPU memory fraction and falls back to CPU only in `auto` mode. LightGBM is CPU-based in this configuration.
8. No test-set labels are used.

## Hardware notes
- Recommended on 16 GB RAM / RTX 4060 8 GB: close memory-heavy apps before running.
- The V2 runner is sequential; it does not launch multiple GPU jobs.
- Set `CPU_THREADS=3` or `4` in `.env` if Windows becomes unresponsive.
- `GPU_RAM_PART=0.45` is the supplied conservative default for an 8 GB RTX 4060. It can be lowered further if the GPU is shared with displays or other applications. Project `.env` values are loaded by the settings module.
- The V2 feature builder copies only target, keys and approved metadata to reduce peak RAM. The runner uses pandas and stores fold outputs in compressed Parquet. If system RAM becomes constrained, run `--device cpu` and close other applications.

## Important interpretation
The reported fold metrics represent a recursive 19-month evaluation, unlike the inner one-step-ahead holdout used only to select early-stopping iteration counts. WAPE is undefined when the sum of absolute actual demand is zero; such values are reported as NaN. Compare model performance across all folds and segments, not only the first fold. A large train-to-outer-fold WAPE gap is an overfitting warning, but it must be interpreted alongside the recursive 19-month horizon and demand mix.

This is an evaluation engine, not a guarantee of a particular WAPE. The best model should be selected from out-of-fold evidence, and the final forecast must be generated only after the validation results have been inspected.
