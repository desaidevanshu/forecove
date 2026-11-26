import pandas as pd

KEYS = ["Date", "SKU_ID", "Region"]

def reconstruct_demand(train, stockouts):
    out = train.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    st = stockouts.copy()
    st["Date"] = pd.to_datetime(st["Date"].astype(str), format="%Y-%m", errors="coerce")
    for c in ["Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]:
        if c in st:
            st[c] = pd.to_numeric(st[c], errors="coerce")
    cols = KEYS + [c for c in ["Requested_Units", "Shipped_Units", "Backordered_Units",
                               "Lost_Units", "Fill_Rate_Pct", "Stockout_Days", "Reason"] if c in st]
    st = st[cols].drop_duplicates(KEYS, keep="last")
    out = out.merge(st, on=KEYS, how="left", suffixes=("", "_stockout"))
    out["Demand_Observed"] = pd.to_numeric(out["Units_Sold"], errors="coerce")
    matched = out["Requested_Units"].notna()
    # The brief defines Requested_Units as true demand for a matched stockout month.
    out.loc[matched, "Demand_Observed"] = out.loc[matched, "Requested_Units"]
    out["Demand_Source"] = "shipment_proxy_stockout_file_incomplete"
    out.loc[matched, "Demand_Source"] = "stockout_requested_units"
    out["Stockout_Matched"] = matched
    return out
