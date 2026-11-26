import pandas as pd
from ml.config.settings import DATA_RAW, FORECASTS

def validate_submission():
    test = pd.read_csv(DATA_RAW / "test.csv", usecols=["Date", "SKU_ID", "Region"])
    pred_path = FORECASTS / "final_submission.csv"
    pred = pd.read_csv(pred_path)
    required = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert list(pred.columns) == required, f"Expected columns {required}"
    assert len(pred) == len(test), f"Expected {len(test)} rows, got {len(pred)}"
    assert not pred[required].isna().any().any(), "Null values found"
    assert not pred.duplicated(["Date", "SKU_ID", "Region"]).any(), "Duplicate forecast keys"
    assert (pd.to_numeric(pred["Units_Sold_Forecast"]) >= 0).all(), "Negative forecast"
    a = test.copy()
    b = pred.copy()
    a["Date"] = pd.to_datetime(a["Date"], errors="coerce").dt.strftime("%Y-%m")
    b["Date"] = pd.to_datetime(b["Date"], errors="coerce").dt.strftime("%Y-%m")
    merged = a.merge(b, on=["Date", "SKU_ID", "Region"], how="outer", indicator=True)
    assert (merged["_merge"] == "both").all(), "Forecast keys do not exactly match test keys"
    pred["Units_Sold_Forecast"] = pred["Units_Sold_Forecast"].round().astype("int64")
    pred.to_csv(pred_path, index=False)
    print(f"Submission valid: {len(pred)} rows")
    return True

if __name__ == "__main__":
    validate_submission()
