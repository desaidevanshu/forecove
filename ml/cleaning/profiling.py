import json
from pathlib import Path
import pandas as pd
from ml.ingestion.load_data import REQUIRED, load_csv
from ml.config.settings import REPORTS, DATA_RAW

def profile_all():
    summary = {}
    for name in REQUIRED:
        df = load_csv(name)
        summary[name] = {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "columns_detail": {
                c: {"dtype": str(df[c].dtype),
                    "missing": int(df[c].isna().sum()),
                    "unique": int(df[c].nunique(dropna=True))}
                for c in df.columns
            }
        }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    for name, s in summary.items():
        rows.append({"file": name, "rows": s["rows"], "columns": s["columns"],
                     "missing_cells": s["missing_cells"], "duplicate_rows": s["duplicate_rows"]})
    pd.DataFrame(rows).to_csv(REPORTS / "data_profile.csv", index=False)
    return summary
