"""
FootPrint AI — Data Engineer Cleaning Pipeline (v2 — includes 5 new columns)
Input:  data/raw/foot_traffic.csv
Output: data/clean/foot_traffic.parquet  (snappy, pyarrow)
Log:    logs/data_engineer.log  +  logs/pipeline.log

New columns handled:
  distance_to_poi_km      float, km  — must be >= 0
  prior_visits_30d        int, 0..N  — must be >= 0
  days_since_last_visit   int; -1 sentinel kept (no prior visit in window)
  ad_timestamp            datetime; NaT kept for unexposed rows (~69%)
  time_to_visit_hours     float; NaN kept for unexposed rows (~69%)
"""

import os
import sys
import datetime
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE      = r"C:\Users\91946\OneDrive\Desktop\footprint-ai"
RAW_CSV   = os.path.join(BASE, "data", "raw",   "foot_traffic.csv")
CLEAN_PQ  = os.path.join(BASE, "data", "clean", "foot_traffic.parquet")
LOG_PIPE  = os.path.join(BASE, "logs", "pipeline.log")
LOG_DE    = os.path.join(BASE, "logs", "data_engineer.log")

os.makedirs(os.path.dirname(CLEAN_PQ),  exist_ok=True)
os.makedirs(os.path.dirname(LOG_PIPE),  exist_ok=True)

RUN_TS = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(path, msg):
    ts   = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

def lde(msg):
    log(LOG_DE, msg)

def lpipe(msg):
    log(LOG_PIPE, msg)

# ---------------------------------------------------------------------------
# 1. LOAD RAW
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW_CSV, low_memory=False)
rows_in = len(df)
cols_in = df.shape[1]

lde(f"=== FootPrint AI — Data-Engineer Pipeline  run={RUN_TS} ===")
lde(f"Loaded raw CSV: {rows_in:,} rows x {cols_in} cols")
lpipe(f"LOAD  rows_in={rows_in}  cols={cols_in}  run={RUN_TS}")

null_raw = df.isnull().sum()
lde("Null counts (raw, non-zero only):\n" +
    "\n".join(f"  {c}: {n:,}" for c, n in null_raw.items() if n > 0))

# ---------------------------------------------------------------------------
# 2. NORMALISE COLUMN NAMES → snake_case
# ---------------------------------------------------------------------------
df.columns = (
    df.columns
      .str.strip()
      .str.lower()
      .str.replace(r"[\s\-]+", "_", regex=True)
      .str.replace(r"[^\w]",   "",  regex=True)
)
lde(f"Columns after normalisation: {list(df.columns)}")

# ---------------------------------------------------------------------------
# 3. DROP DUPLICATES on visit_id
# ---------------------------------------------------------------------------
before_dedup = len(df)
df = df.drop_duplicates(subset=["visit_id"])
dropped_dupes = before_dedup - len(df)
lde(f"Duplicates dropped (visit_id): {dropped_dupes:,}")

# ---------------------------------------------------------------------------
# 4. DTYPE CASTING
# ---------------------------------------------------------------------------

# --- datetime ---
df["visit_date"]   = pd.to_datetime(df["visit_date"],   errors="coerce").dt.normalize()
df["ad_timestamp"] = pd.to_datetime(df["ad_timestamp"], errors="coerce")   # NaT for unexposed

# --- numeric (existing) ---
for col in ["hour_of_day", "dwell_time_mins", "temperature_f", "lat", "lng"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# --- numeric (new columns) ---
df["distance_to_poi_km"]    = pd.to_numeric(df["distance_to_poi_km"],    errors="coerce")
df["prior_visits_30d"]      = pd.to_numeric(df["prior_visits_30d"],      errors="coerce")
df["days_since_last_visit"] = pd.to_numeric(df["days_since_last_visit"], errors="coerce")
df["time_to_visit_hours"]   = pd.to_numeric(df["time_to_visit_hours"],   errors="coerce")

# --- booleans → Int8 (nullable) ---
for col in ["is_repeat_visitor", "campaign_exposed", "visit_after_ad"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# --- categoricals ---
cat_cols = ["poi_name", "poi_category", "day_of_week", "audience_segment", "weather"]
for col in cat_cols:
    df[col] = df[col].astype("category")

lde("Dtype casting complete.")

# ---------------------------------------------------------------------------
# 5. RANGE VALIDATION
#    Rules:
#      hour_of_day          0–23
#      dwell_time_mins      > 0
#      lat                  18.0–72.0  (US incl. AK/HI)
#      lng                  -180.0 to -65.0
#      temperature_f        -30 to 130
#      distance_to_poi_km   >= 0
#      prior_visits_30d     >= 0
#      days_since_last_visit >= -1  (-1 is the valid sentinel)
#      is_repeat_visitor / campaign_exposed / visit_after_ad  in {0, 1}
#    DO NOT drop rows with NaN in ad_timestamp or time_to_visit_hours.
#    DO NOT drop rows where days_since_last_visit == -1.
# ---------------------------------------------------------------------------
before_val = len(df)

bad_visit_date  = df["visit_date"].isna()
bad_hour        = ~df["hour_of_day"].between(0, 23)
bad_dwell       = ~(df["dwell_time_mins"] > 0)
bad_lat         = ~df["lat"].between(18.0, 72.0)
bad_lng         = ~df["lng"].between(-180.0, -65.0)
bad_temp        = ~df["temperature_f"].between(-30, 130)
bad_dist        = ~(df["distance_to_poi_km"] >= 0)
bad_prior       = ~(df["prior_visits_30d"] >= 0)
bad_days        = df["days_since_last_visit"] < -1      # -1 is OK, below -1 is not
bad_bool_repeat = ~df["is_repeat_visitor"].isin([0, 1])
bad_bool_camp   = ~df["campaign_exposed"].isin([0, 1])
bad_bool_visit  = ~df["visit_after_ad"].isin([0, 1])

bad_mask = (
    bad_visit_date | bad_hour | bad_dwell |
    bad_lat | bad_lng | bad_temp |
    bad_dist | bad_prior | bad_days |
    bad_bool_repeat | bad_bool_camp | bad_bool_visit
)

lde(f"Range validation — rows failing (may overlap):")
lde(f"  bad visit_date (NaT):          {bad_visit_date.sum():,}")
lde(f"  bad hour_of_day (0-23):        {bad_hour.sum():,}")
lde(f"  bad dwell_time_mins (>0):      {bad_dwell.sum():,}")
lde(f"  bad lat (18-72):               {bad_lat.sum():,}")
lde(f"  bad lng (-180 to -65):         {bad_lng.sum():,}")
lde(f"  bad temperature_f (-30-130):   {bad_temp.sum():,}")
lde(f"  bad distance_to_poi_km (>=0):  {bad_dist.sum():,}")
lde(f"  bad prior_visits_30d (>=0):    {bad_prior.sum():,}")
lde(f"  bad days_since_last_visit(<-1):{bad_days.sum():,}")
lde(f"  bad is_repeat_visitor:         {bad_bool_repeat.sum():,}")
lde(f"  bad campaign_exposed:          {bad_bool_camp.sum():,}")
lde(f"  bad visit_after_ad:            {bad_bool_visit.sum():,}")
lde(f"Total unique rows failing validation: {bad_mask.sum():,}")

df = df[~bad_mask].copy()
dropped_invalid = before_val - len(df)
lde(f"Rows dropped (range/null violations): {dropped_invalid:,}")
lde(f"Rows remaining after validation: {len(df):,}")

# ---------------------------------------------------------------------------
# 6. FILL / CAST after validation
# ---------------------------------------------------------------------------
# Fill remaining nulls in categorical string cols with 'Unknown'
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].cat.add_categories("Unknown").fillna("Unknown")

# Cast bool columns to Int8 now that {0,1} is enforced
for col in ["is_repeat_visitor", "campaign_exposed", "visit_after_ad"]:
    df[col] = df[col].astype("Int8")

# prior_visits_30d → Int16 (non-negative int)
df["prior_visits_30d"]      = df["prior_visits_30d"].astype("Int16")
# days_since_last_visit → Int16 (-1 sentinel preserved)
df["days_since_last_visit"] = df["days_since_last_visit"].astype("Int16")

# ---------------------------------------------------------------------------
# 7. TIME FEATURE ENGINEERING
#    (ad_timestamp features are intentionally skipped — modeler will derive)
# ---------------------------------------------------------------------------
df["month"]        = df["visit_date"].dt.month.astype("Int8")
df["week_of_year"] = df["visit_date"].dt.isocalendar().week.astype("Int16")
df["quarter"]      = df["visit_date"].dt.quarter.astype("Int8")
df["is_weekend"]   = df["day_of_week"].isin(["Saturday", "Sunday"]).astype("Int8")

def hour_to_day_part(h):
    if pd.isna(h):
        return "unknown"
    h = int(h)
    if   5  <= h <= 11: return "morning"
    elif 12 <= h <= 16: return "afternoon"
    elif 17 <= h <= 20: return "evening"
    else:               return "night"

df["day_part"] = df["hour_of_day"].apply(hour_to_day_part).astype("category")

engineered = ["month", "week_of_year", "quarter", "is_weekend", "day_part"]
lde(f"Engineered time features added: {engineered}")

# ---------------------------------------------------------------------------
# 8. FINAL NULL AUDIT — key new columns
# ---------------------------------------------------------------------------
null_ad_ts  = df["ad_timestamp"].isna().sum()
null_ttv    = df["time_to_visit_hours"].isna().sum()
sentinel_dslv = (df["days_since_last_visit"] == -1).sum()

lde("Null / sentinel audit (post-clean):")
lde(f"  ad_timestamp NaT:              {null_ad_ts:,}  ({null_ad_ts/len(df)*100:.1f}% of rows)")
lde(f"  time_to_visit_hours NaN:       {null_ttv:,}  ({null_ttv/len(df)*100:.1f}% of rows)")
lde(f"  days_since_last_visit == -1:   {sentinel_dslv:,}  ({sentinel_dslv/len(df)*100:.1f}% of rows)")

# ---------------------------------------------------------------------------
# 9. WRITE PARQUET (category → string for parquet compatibility)
# ---------------------------------------------------------------------------
df_out = df.copy()
for col in df_out.select_dtypes("category").columns:
    df_out[col] = df_out[col].astype(str)

table = pa.Table.from_pandas(df_out, preserve_index=False)
pq.write_table(table, CLEAN_PQ, compression="snappy")
lde(f"Parquet written: {CLEAN_PQ}")

# ---------------------------------------------------------------------------
# 10. VERIFY OUTPUT EXISTS
# ---------------------------------------------------------------------------
if not os.path.exists(CLEAN_PQ):
    lde("ERROR: output parquet was NOT created!")
    sys.exit(1)

file_kb = os.path.getsize(CLEAN_PQ) / 1024
file_mb = file_kb / 1024
lde(f"Output verified. Size: {file_kb:.0f} KB ({file_mb:.2f} MB)")

# ---------------------------------------------------------------------------
# 11. FINAL LOG SUMMARY
# ---------------------------------------------------------------------------
rows_out = len(df_out)
cols_out = df_out.shape[1]

lde("=== PIPELINE SUMMARY ===")
lde(f"  rows_in:                       {rows_in:,}")
lde(f"  rows_out:                      {rows_out:,}")
lde(f"  dropped (dupes):               {dropped_dupes:,}")
lde(f"  dropped (range/null):          {dropped_invalid:,}")
lde(f"  total dropped:                 {rows_in - rows_out:,}  ({(rows_in - rows_out)/rows_in*100:.2f}%)")
lde(f"  final column count:            {cols_out}")
lde(f"  null [ad_timestamp]:           {null_ad_ts:,}")
lde(f"  null [time_to_visit_hours]:    {null_ttv:,}")
lde(f"  sentinel [days_since==-1]:     {sentinel_dslv:,}")
lde(f"  output path:                   {CLEAN_PQ}")
lde(f"  output size:                   {file_mb:.2f} MB")
lde("Pipeline completed successfully.")

lpipe(f"CLEAN rows_out={rows_out}  dropped={rows_in - rows_out}  cols={cols_out}")
lpipe(f"OUTPUT {CLEAN_PQ}  size_kb={file_kb:.0f}")

# Machine-readable result line for calling agent
print(
    "RESULT",
    f"rows_in={rows_in}",
    f"rows_out={rows_out}",
    f"cols_out={cols_out}",
    f"null_ad_timestamp={null_ad_ts}",
    f"null_time_to_visit_hours={null_ttv}",
    f"sentinel_days_since_last_visit_minus1={sentinel_dslv}",
    f"file_mb={file_mb:.2f}",
)
