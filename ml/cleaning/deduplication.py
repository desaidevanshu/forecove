import pandas as pd

def resolve_duplicate_record_ids(df):
    out = df.copy()
    if "Load_Timestamp" in out:
        out["Load_Timestamp"] = pd.to_datetime(out["Load_Timestamp"], errors="coerce")
    if "Record_ID" in out:
        out = out.sort_values("Load_Timestamp", na_position="first")
        out = out.drop_duplicates("Record_ID", keep="last")
    return out

def enforce_monthly_key(df):
    out = df.copy()
    keys = ["Date", "SKU_ID", "Region"]
    if all(k in out.columns for k in keys):
        # Multiple legitimate transaction lines are aggregated after Record_ID deduplication.
        agg = {}
        for c in out.columns:
            if c in keys:
                continue
            if c == "Units_Sold":
                agg[c] = "sum"
            elif c in ["Revenue_USD"]:
                agg[c] = "sum"
            elif c in ["Unit_Price_USD"]:
                agg[c] = "median"
            elif c in ["Year", "Month"]:
                agg[c] = "first"
            else:
                agg[c] = "last"
        out = out.groupby(keys, as_index=False, dropna=False).agg(agg)
    return out
