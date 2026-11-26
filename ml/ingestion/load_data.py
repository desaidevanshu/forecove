from pathlib import Path
import pandas as pd
from ml.config.settings import DATA_RAW

REQUIRED = [
    "train.csv", "test.csv", "macro_indicators.csv", "sku_master.csv",
    "events_calendar.csv", "inventory_stockouts.csv", "sample_submission.csv"
]

def load_csv(name, usecols=None):
    path = DATA_RAW / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Put the supplied CSV files in data/raw/.")
    return pd.read_csv(path, usecols=usecols, low_memory=False)

def load_all():
    missing = [f for f in REQUIRED if not (DATA_RAW / f).exists()]
    if missing:
        raise FileNotFoundError("Missing files in data/raw/: " + ", ".join(missing))
    return {
        "train": load_csv("train.csv"),
        "test": load_csv("test.csv"),
        "macro": load_csv("macro_indicators.csv"),
        "sku": load_csv("sku_master.csv"),
        "events": load_csv("events_calendar.csv"),
        "stockouts": load_csv("inventory_stockouts.csv"),
        "sample": load_csv("sample_submission.csv"),
    }
