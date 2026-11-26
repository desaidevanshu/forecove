# Forecove
## AI Demand Intelligence & Planning Control Tower

A reproducible, RAM-conscious demand forecasting project for the MKS Hackathon Phase 2 brief.

### What is included
- Data profiling, cleaning, duplicate resolution and revenue checks.
- Stockout-aware demand reconstruction using validated `Requested_Units`.
- Demand segmentation (stable / intermittent / seasonal / volatile / emerging / declining).
- Leakage-aware lag and rolling features.
- Seasonal-naive and Croston/SBA-style baselines.
- CatBoost and LightGBM global model candidates with CPU fallback.
- Rolling-origin validation and WAPE / bias / MAE / RMSE metrics.
- 19-month forecasting, lifecycle constraints, submission validation.
- FastAPI endpoints backed by generated artifacts.
- React + Vite + TypeScript dashboard in a restrained Neo-Brutalist design.
- Hardware monitor and tests.

### Important data semantics
The problem statement says `Date` is authoritative, duplicate `Record_ID` rows retain the latest `Load_Timestamp`, zero sales are not missing rows, stockout `Requested_Units` is true demand for matched records, and the target is unconstrained demand. The stockout file is incomplete, so unmatched shipments must be treated as a demand proxy with an explicit uncertainty flag, not asserted to be true demand.

Future macro indicators must only be used if they were genuinely available as forecasts at the simulated forecast origin. This starter pipeline conservatively uses lagged macro values for training features and does not assume future realised macro values are known.

### 1. Requirements
- Windows 11
- Python 3.11 recommended
- Node.js 20+
- NVIDIA driver for optional CatBoost GPU training
- 16 GB RAM / RTX 4060 8 GB supported with conservative settings

### 2. Put the data in place
Extract the supplied dataset ZIP and copy these seven CSVs into `data/raw/`:
- train.csv
- test.csv
- macro_indicators.csv
- sku_master.csv
- events_calendar.csv
- inventory_stockouts.csv
- sample_submission.csv

Do not commit the raw data or secrets to GitHub.

### 3. Backend setup (PowerShell, project root)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Optional GPU verification:
```powershell
python -m ml.utils.check_gpu
```
A failed GPU test is not fatal; set `NEXUS_USE_GPU=0` or use `--device cpu`.

### 4. Run the pipeline
```powershell
python run_pipeline.py --stage all --device auto
```
Stages:
```powershell
python run_pipeline.py --stage profile
python run_pipeline.py --stage clean
python run_pipeline.py --stage features
python run_pipeline.py --stage backtest --device cpu
python run_pipeline.py --stage train --device auto
python run_pipeline.py --stage forecast --device auto
python run_pipeline.py --stage validate
```
The pipeline writes machine-readable artifacts under `outputs/`. It never modifies `data/raw/`.

### 5. Run the API
From project root:
```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
- API: http://127.0.0.1:8000
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

### 6. Run the frontend
In another terminal:
```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```
Open http://localhost:5173.

### 7. Model methodology and limitations
This is a working baseline implementation, not a claim of winning accuracy. It uses chronological validation, shifted lag/rolling features, no random split, and no target values from the test set. It should be treated as a benchmark platform: inspect fold metrics and improve the model only when validation evidence supports the change.

The included backtest runner evaluates several chronological origins. For the 19-month final horizon, it uses direct horizon features and recursive lag updates for future months; predicted values, never future actual targets, feed later recursive steps. Macro availability and event knowledge must be reviewed before any production use.

The current global ML model is trained on pooled SKU-region-month rows. CatBoost GPU support depends on compatible NVIDIA drivers and installed package support. LightGBM defaults to CPU. No multiple GPU jobs run concurrently.

### 8. Tests
```powershell
python -m pytest tests -q
```

### 9. V2 and V3 model engines
The original V2 chronological runner and artifacts are preserved:
```powershell
python -m scripts.run_ml_v2 --device auto
# Faster V2 baseline without candidate tuning:
python -m scripts.run_ml_v2 --device auto --no-tune
```

V3 adds CatBoost, LightGBM, CPU XGBoost and a PyTorch LSTM, plus simple-average,
inner-validation-weighted and segment-aware ensembles. It uses the same six
rolling origins and 19-month horizon. Model weights are learned only from
fold-local inner validation; the outer fold is reserved for evaluation. The
out-of-sample WAPE comparison selects the final champion, which may be an
individual model or an ensemble.

Run the V3 workflow from the repository root in PowerShell:
```powershell
python run_pipeline.py --stage clean
python -m scripts.run_ml_v3 --device auto --stage backtest
# Resume completed folds after an interrupted backtest:
python -m scripts.run_ml_v3 --device auto --stage backtest --resume
python -m scripts.run_ml_v3 --device auto --stage train
python -m scripts.run_ml_v3 --device auto --stage forecast
python -m pytest tests -q
```
Or run all three V3 stages in sequence:
```powershell
python -m scripts.run_ml_v3 --device auto --stage all
```
The complete chronological backtest is computationally intensive. Progress is
printed at each fold and model. Completed folds are checkpointed and can be
reused with `--resume` only when data and settings match. V3 artifacts are
isolated under `outputs/experiments/ml_engine_v3/`, with trained models under
`outputs/models/ml_engine_v3/`. The V3 forecast stage writes
`outputs/forecasts/final_submission.csv` and invokes the existing validator.

V3 output includes fold and aggregate metrics, ensemble comparisons and weights,
segment and SKU-region diagnostics, residual analysis, monthly actual-versus-
predicted values, feature importance, configuration, and training summaries.
Unknown region labels are logged and retained instead of being silently dropped.
The model matrices exclude full-history demand profile and growth fields.

The API exposes V3 artifacts under `/api/v1/v3/`, including model comparison,
regional and family metrics, forecasts, ensemble configuration, diagnostics and
training status. Start training asynchronously with:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/v3/train `
  -ContentType "application/json" -Body '{"stage":"all"}'
```
Poll `/api/v1/v3/training-status` for the job result. Training is run in a
separate Python process and is not performed in a prediction request.

The React **Forecast & Accuracy** page uses these forecast endpoints:

- `GET /api/v1/v3/forecast-options` returns available SKU-region combinations,
  regions, supported forecast months, and model choices.
- `GET /api/v1/v3/forecast-options?sku=BSS-001&region=North%20America` returns
  the months available for that SKU-region pair.
- `POST /api/v1/v3/forecasts/generate` accepts
  `{"sku":"BSS-001","region":"North America","start_month":"2026-11","horizon_months":19}`.
  `selected_model` defaults to `SegmentAwareEnsemble`; other V3 models and
  ensemble choices can be selected explicitly. The response includes the
  selected model and SKU-region-month forecast records and summary totals.
- Unsupported filters and date ranges return a clear 404 or 422; missing trained
  model/weight artifacts return 503 rather than placeholder forecasts.

Forecast generation requires the cleaned
`outputs/cleaned_data/reconstructed_demand.parquet` and `test.parquet`, the V3
weights at `outputs/experiments/ml_engine_v3/ensemble_weights.json`, and trained
models under `outputs/models/ml_engine_v3/`. Run the V3 backtest and training
stages first. The default segment-aware result uses the saved global and
segment-specific weights; it does not use mock data or replace those weights
with frontend constants.

Run the backend and frontend in separate PowerShell terminals from the project
root:

```powershell
# Terminal 1
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, select **Forecast & Accuracy**, choose the SKU,
region, start month, horizon and model, then select **Generate Forecast**. Run
the frontend checks with `npm test` and the backend checks with
`python -m pytest tests -q`.

### 10. Deploy the backend to Vercel

The backend is a read-only FastAPI deployment on Vercel. Vercel serves the app
from the root `app.py` entrypoint. Runtime dependencies are in
`requirements.txt`; local training, development, and test tools are in
`requirements-dev.txt`. The deployment pins Python 3.12 in `.python-version`.

The complete `SegmentAwareEnsemble` requires CatBoost, LightGBM, XGBoost,
PyTorch, NumPy, pandas, SciPy, scikit-learn, and PyArrow. This dependency set
exceeds Vercel's standard 500 MB function bundle limit. Enable Vercel's **Large
Functions** public beta (up to 5 GB on Fluid Compute) before deploying; this
configuration is not expected to build under the standard limit.

Generate the serving artifacts locally before deploying:

```powershell
python run_pipeline.py --stage clean
python -m scripts.run_ml_v3 --device cpu --stage backtest
python -m scripts.run_ml_v3 --device cpu --stage train
python -m scripts.run_ml_v3 --device cpu --stage forecast
python run_pipeline.py --stage profile
```

The deployment uses the cleaned history and test keys, saved V3 model files,
saved ensemble weights and dashboard reports. `.gitignore` allows only these
serving artifacts (plus the macro-indicator CSV) to be tracked; Vercel excludes
raw training datasets and unused backtest checkpoints. These generated files
contain data-derived information: use a private repository and verify your
dataset-sharing permissions before pushing or deploying them.

From the project root, authenticate and deploy with the Vercel CLI:

```powershell
npx vercel login
npx vercel link
npx vercel --prod
```

In the Vercel project settings, set `CORS_ORIGINS` to the exact deployed
frontend origin (for example, `https://your-frontend.vercel.app`). For local
development, the default remains `http://localhost:5173` and
`http://127.0.0.1:5173`. Set the frontend's `VITE_API_URL` to
`https://your-backend.vercel.app/api/v1` before building it. Confirm the
deployment with `/health` and `/docs`.

Model training is intentionally unavailable in Vercel Functions:
`POST /api/v1/v3/train` returns HTTP 501 there. Train and regenerate artifacts
locally, then redeploy. Forecast and dashboard requests use the bundled saved
artifacts and never fabricate fallback values. A successful code build still
requires the Large Functions beta and all serving artifacts to be present in
the deployment.

### 11. Submission validation
The final file is `outputs/forecasts/final_submission.csv`. It must contain exactly the test keys and a non-negative integer `Units_Sold_Forecast`. The validator checks row count, key coverage, duplicates, nulls and non-negative values.

### 12. Environment and resource controls
- `MAX_RAM_GB` is a warning threshold, not a hard OS memory cap.
- `GPU_RAM_PART` is passed to CatBoost where supported.
- `CPU_THREADS` controls estimator thread count.
- Training is sequential to avoid competing for VRAM.
- Keep browser tabs and other GPU applications limited during training.
- `.env.example` documents XGBoost and LSTM batch, sequence, epoch and GPU-free-
  memory controls. XGBoost remains CPU-only; the LSTM uses CPU when CUDA or the
  configured free-VRAM threshold is unavailable.

### 13. Project structure
See the `ml/`, `backend/`, `frontend/`, `scripts/`, and `tests/` directories. Generated outputs are intentionally excluded from Git.
