import re
import logging
import pandas as pd

logger = logging.getLogger(__name__)

REGION_MAP = {
    "north america": "North America",
    "north-america": "North America",
    "northamerica": "North America",
    "n. america": "North America",
    "n america": "North America",
    "na": "North America",
    "europe": "Europe",
    "eu": "Europe",
    "asia pacific": "Asia Pacific",
    "asia-pacific": "Asia Pacific",
    "apac": "Asia Pacific",
    "india": "India",
    "latin america": "Latin America",
    "latin-america": "Latin America",
    "latam": "Latin America",
    "middle east & africa": "Middle East & Africa",
    "middle east and africa": "Middle East & Africa",
    "middle east africa": "Middle East & Africa",
    "m&e": "Middle East & Africa",
    "me&a": "Middle East & Africa",
    "mea": "Middle East & Africa",
}
CANONICAL_REGIONS = (
    "Asia Pacific",
    "Europe",
    "India",
    "Latin America",
    "Middle East & Africa",
    "North America",
)
CHANNEL_MAP = {
    "direct oem": "Direct OEM",
    "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor",
    "tier 1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "export": "Export",
}

def norm_key(value):
    if pd.isna(value):
        return value
    return re.sub(r"\s+", " ", str(value).strip()).lower()

def standardize_labels(df):
    out = df.copy()
    for col in ["Region", "Sales_Channel", "Product_Family", "Business_Unit",
                "SKU_ID", "Customer_Name"]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    if "Region" in out:
        original = out["Region"]
        normalized = original.map(lambda x: REGION_MAP.get(norm_key(x), x))
        unknown = sorted(
            str(value) for value in normalized.dropna().unique()
            if value not in CANONICAL_REGIONS
        )
        if unknown:
            logger.warning("Unknown region values retained without mapping: %s", unknown)
        out["Region"] = normalized
    if "Sales_Channel" in out:
        out["Sales_Channel"] = out["Sales_Channel"].map(lambda x: CHANNEL_MAP.get(norm_key(x), x))
    return out
