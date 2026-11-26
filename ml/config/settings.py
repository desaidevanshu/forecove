from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
REPORTS = OUTPUTS / "reports"
CLEANED = OUTPUTS / "cleaned_data"
FEATURES = OUTPUTS / "features"
MODELS = OUTPUTS / "models"
FORECASTS = OUTPUTS / "forecasts"
METRICS = OUTPUTS / "metrics"
ANOMALIES = OUTPUTS / "anomalies"
PROCUREMENT = OUTPUTS / "procurement"

CPU_THREADS = int(os.getenv("CPU_THREADS", "4"))
MAX_RAM_GB = float(os.getenv("MAX_RAM_GB", "9"))
GPU_RAM_PART = float(os.getenv("GPU_RAM_PART", "0.55"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
XGBOOST_N_ESTIMATORS = int(os.getenv("XGBOOST_N_ESTIMATORS", "700"))
LSTM_SEQUENCE_LENGTH = int(os.getenv("LSTM_SEQUENCE_LENGTH", "12"))
LSTM_BATCH_SIZE = int(os.getenv("LSTM_BATCH_SIZE", "128"))
LSTM_HIDDEN_SIZE = int(os.getenv("LSTM_HIDDEN_SIZE", "64"))
LSTM_MAX_EPOCHS = int(os.getenv("LSTM_MAX_EPOCHS", "12"))
LSTM_PATIENCE = int(os.getenv("LSTM_PATIENCE", "3"))
LSTM_GPU_MIN_FREE_GB = float(os.getenv("LSTM_GPU_MIN_FREE_GB", "3"))

if os.getenv("VERCEL") != "1":
    for path in [DATA_PROCESSED, REPORTS, CLEANED, FEATURES, MODELS,
                 FORECASTS, METRICS, ANOMALIES, PROCUREMENT]:
        path.mkdir(parents=True, exist_ok=True)
