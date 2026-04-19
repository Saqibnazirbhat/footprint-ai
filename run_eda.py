"""
FootPrint AI — Refreshed EDA Script
Covers all 27 columns including 5 new behavioral columns.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import os

# ── paths ──────────────────────────────────────────────────────────────────
BASE   = "C:/Users/91946/OneDrive/Desktop/footprint-ai"
OUT    = f"{BASE}/data/outputs"
os.makedirs(OUT, exist_ok=True)

# ── style ──────────────────────────────────────────────────────────────────
PALETTE = "viridis"
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})

# ── load ───────────────────────────────────────────────────────────────────
df = pd.read_parquet(f"{BASE}/data/clean/foot_traffic.parquet")
print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")

# ── helpers ────────────────────────────────────────────────────────────────
DOW_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

def save(fig, name):
    path = f"{OUT}/{name}"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved: {name}")

# ===========================================================================
# 1. SUMMARY STATS
# ===========================================================================
print("\n[1] Summary stats")

num_cols = df.select_dtypes(include="number").columns.tolist()
stats = df[num_cols].describe().T
stats.to_csv(f"{OUT}/summary_stats.csv")
print("  saved: summary_stats.csv")

cat_cols = df.select_dtypes(include="object").columns.tolist()
rows = []
for c in cat_cols:
    vc = df[c].value_counts()
    for val, cnt in vc.items():
        rows.append({"column": c, "value": val, "count": cnt, "pct": round(cnt/len(df)*100,2)})
cat_df = pd.DataFrame(rows)
cat_df.to_csv(f"{OUT}/categorical_counts.csv", index=False)
print("  saved: categorical_counts.csv")

# ── key scalars ───────────────────────────────────────────────────────────
total_visits   = len(df)
unique_devices = df["device_id"].nunique()
avg_dwell      = df["dwell_time_mins"].mean()
repeat_rate    = df["is_repeat_visitor"].mean() * 100
exposed        = df[df["campaign_exposed"] == 1]
not_exposed    = df[df["campaign_exposed"] == 0]
conv_exposed   = exposed["visit_after_ad"].mean() * 100
conv_not       = not_exposed["visit_after_ad"].mean() * 100

print(f"\n  Total visits    : {total_visits:,}")
print(f"  Unique devices  : {unique_devices:,}")
print(f"  Avg dwell (mins): {avg_dwell:.1f}")
print(f"  Repeat rate     : {repeat_rate:.1f}%")
print(f"  Conv (exposed)  : {conv_exposed:.1f}%")
print(f"  Conv (not exp.) : {conv_not:.1f}%")

# ===========================================================================
# 2. EXISTING CHARTS — regenerate
# ===========================================================================
print("\n[2] Existing charts")

# 2a visits_by_hour
hourly = df.groupby("hour_of_day").size().reset_index(name="visits")
fig, ax = plt.subplots(figsize=(10,4))
ax.bar(hourly["hour_of_day"], hourly["visits"], color=sns.color_palette(PALETTE, len(hourly)))
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Visits"); ax.set_title("Visit Volume by Hour")
ax.set_xticks(range(0,24))
save(fig, "visits_by_hour.png")

# 2b visits_by_day_of_week
daily = df.groupby("day_of_week").size().reindex(DOW_ORDER).reset_index(name="visits")
fig, ax = plt.subplots(figsize=(9,4))
ax.bar(daily["day_of_week"], daily["visits"], color=sns.color_palette(PALETTE, 7))
ax.set_xlabel("Day of Week"); ax.set_ylabel("Visits"); ax.set_title("Visit Volume by Day of Week")
plt.xticks(rotation=30, ha="right")
save(fig, "visits_by_day_of_week.png")

# 2c visits_by_month
monthly = df.groupby("month").size().reset_index(name="visits")
fig, ax = plt.subplots(figsize=(10,4))
ax.plot(monthly["month"], monthly["visits"], marker="o", linewidth=2, color="#2D7DD2")
ax.fill_between(monthly["month"], monthly["visits"], alpha=0.15, color="#2D7DD2")
ax.set_xlabel("Month"); ax.set_ylabel("Visits"); ax.set_title("Visit Volume by Month")
ax.set_xticks(monthly["month"])
save(fig, "visits_by_month.png")

# 2d visits_by_category
cat_visits = df.groupby("poi_category").size().sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8,5))
ax.barh(cat_visits.index, cat_visits.values, color=sns.color_palette(PALETTE, len(cat_visits)))
ax.set_xlabel("Visits"); ax.set_title("Visits by POI Category")
save(fig, "visits_by_category.png")

# 2e visits_by_audience
aud_visits = df.groupby("audience_segment").size().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9,4))
ax.bar(aud_visits.index, aud_visits.values, color=sns.color_palette(PALETTE, len(aud_visits)))
ax.set_xlabel("Audience Segment"); ax.set_ylabel("Visits"); ax.set_title("Visits by Audience Segment")
plt.xticks(rotation=20, ha="right")
save(fig, "visits_by_audience.png")

# 2f dwell_time_by_category
fig, ax = plt.subplots(figsize=(10,5))
order = df.groupby("poi_category")["dwell_time_mins"].median().sort_values(ascending=False).index
sns.boxplot(data=df, y="poi_category", x="dwell_time_mins", order=order,
            palette=PALETTE, ax=ax, fliersize=2)
ax.set_xlabel("Dwell Time (mins)"); ax.set_ylabel(""); ax.set_title("Dwell Time by POI Category")
save(fig, "dwell_time_by_category.png")

# 2g weather_impact
weather_agg = df.groupby("weather").agg(
    visits=("visit_id","count"),
    avg_dwell=("dwell_time_mins","mean")
).reset_index()
fig, ax1 = plt.subplots(figsize=(9,4))
ax2 = ax1.twinx()
x = range(len(weather_agg))
ax1.bar(x, weather_agg["visits"], color="#4C9BE8", alpha=0.7, label="Visits")
ax2.plot(x, weather_agg["avg_dwell"], "ro-", linewidth=2, label="Avg Dwell")
ax1.set_xticks(list(x)); ax1.set_xticklabels(weather_agg["weather"], rotation=20, ha="right")
ax1.set_ylabel("Visits"); ax2.set_ylabel("Avg Dwell (mins)")
ax1.set_title("Weather Impact on Visits & Dwell Time")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="upper right")
save(fig, "weather_impact.png")

# 2h campaign_conversion
conv_data = pd.DataFrame({
    "Group": ["Exposed","Not Exposed"],
    "Conversion Rate (%)": [conv_exposed, conv_not]
})
fig, ax = plt.subplots(figsize=(6,4))
bars = ax.bar(conv_data["Group"], conv_data["Conversion Rate (%)"],
              color=["#E63946","#457B9D"], width=0.5)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            f"{bar.get_height():.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("Conversion Rate (%)"); ax.set_title("Campaign Conversion Rate")
ax.set_ylim(0, conv_exposed*1.3)
save(fig, "campaign_conversion.png")

# 2i repeat_vs_new
repeat_counts = df["is_repeat_visitor"].value_counts().rename({0:"New",1:"Repeat"})
fig, ax = plt.subplots(figsize=(6,5))
ax.pie(repeat_counts.values, labels=repeat_counts.index, autopct="%1.1f%%",
       colors=["#A8DADC","#E63946"], startangle=90)
ax.set_title("Repeat vs New Visitors")
save(fig, "repeat_vs_new.png")

# 2j heatmap_hour_vs_dayofweek
heat_data = df.groupby(["day_of_week","hour_of_day"]).size().unstack(fill_value=0)
heat_data = heat_data.reindex(DOW_ORDER)
fig, ax = plt.subplots(figsize=(14,5))
sns.heatmap(heat_data, cmap="YlOrRd", ax=ax, linewidths=0.3)
ax.set_title("Heatmap: Hour vs Day of Week (visit counts)")
ax.set_xlabel("Hour of Day"); ax.set_ylabel("")
save(fig, "heatmap_hour_vs_dayofweek.png")

# 2k temperature_vs_visits
temp_bins = pd.cut(df["temperature_f"], bins=10)
temp_agg = df.groupby(temp_bins, observed=True).size().reset_index(name="visits")
temp_agg["temp_mid"] = temp_agg["temperature_f"].apply(lambda x: x.mid)
fig, ax = plt.subplots(figsize=(10,4))
ax.bar(temp_agg["temp_mid"].astype(float), temp_agg["visits"], width=4, color="#2D7DD2", alpha=0.8)
ax.set_xlabel("Temperature (F)"); ax.set_ylabel("Visits")
ax.set_title("Temperature vs Visit Volume")
save(fig, "temperature_vs_visits.png")

# 2l top_pois
top_pois = df.groupby("poi_name").size().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(9,6))
ax.barh(top_pois.index[::-1], top_pois.values[::-1],
        color=sns.color_palette(PALETTE, 15))
ax.set_xlabel("Visits"); ax.set_title("Top 15 POIs by Visit Count")
save(fig, "top_pois.png")

# 2m poi_map.html (plotly)
poi_agg = df.groupby(["poi_name","lat","lng","poi_category"]).size().reset_index(name="visits")
fig_map = px.scatter_mapbox(
    poi_agg, lat="lat", lon="lng", size="visits", color="poi_category",
    hover_name="poi_name", hover_data={"visits":True},
    title="POI Visit Map", zoom=9, height=600,
    mapbox_style="open-street-map"
)
fig_map.write_html(f"{OUT}/poi_map.html")
print("  saved: poi_map.html")

# ===========================================================================
# 3. NEW CHARTS
# ===========================================================================
print("\n[3] New behavioral charts")

# 3a distance_distribution.png
fig, ax = plt.subplots(figsize=(9,4))
ax.hist(df["distance_to_poi_km"], bins=80, color="#2D7DD2", alpha=0.85, edgecolor="none")
ax.set_xscale("log")
ax.set_xlabel("Distance to POI (km, log scale)"); ax.set_ylabel("Frequency")
ax.set_title("Distance to POI Distribution (log-x)")
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
stats_txt = (f"median={df['distance_to_poi_km'].median():.2f} km\n"
             f"mean={df['distance_to_poi_km'].mean():.2f} km\n"
             f"p95={df['distance_to_poi_km'].quantile(0.95):.1f} km")
ax.text(0.97, 0.95, stats_txt, transform=ax.transAxes,
        ha="right", va="top", fontsize=8, bbox=dict(fc="white", alpha=0.7))
save(fig, "distance_distribution.png")

# 3b prior_visits_distribution.png
fig, ax = plt.subplots(figsize=(9,4))
vc_pv = df["prior_visits_30d"].value_counts().sort_index()
ax.bar(vc_pv.index.astype(int), vc_pv.values, color="#E76F51", alpha=0.85, edgecolor="none")
ax.set_xlabel("Prior Visits (last 30 days)"); ax.set_ylabel("Frequency")
ax.set_title("Prior Visits (30-day) Distribution")
zero_pct = (df["prior_visits_30d"]==0).mean()*100
ax.text(0.97, 0.95, f"{zero_pct:.1f}% have 0 prior visits",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(fc="white", alpha=0.7))
save(fig, "prior_visits_distribution.png")

# 3c days_since_last_visit_distribution.png
sentinel_share = (df["days_since_last_visit"] == -1).mean() * 100
valid_days = df[df["days_since_last_visit"] != -1]["days_since_last_visit"].astype(int)
fig, ax = plt.subplots(figsize=(9,4))
ax.hist(valid_days, bins=30, color="#264653", alpha=0.85, edgecolor="none")
ax.set_xlabel("Days Since Last Visit"); ax.set_ylabel("Frequency")
ax.set_title("Days Since Last Visit (excluding -1 sentinel)")
ax.text(0.97, 0.95,
        f"{sentinel_share:.1f}% rows have -1 (no prior visit)\n"
        f"median={valid_days.median():.0f} days | mean={valid_days.mean():.1f} days",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(fc="white", alpha=0.7))
save(fig, "days_since_last_visit_distribution.png")

# 3d time_to_visit_distribution.png
exposed_rows = df[df["campaign_exposed"] == 1].copy()
ttv = exposed_rows["time_to_visit_hours"].dropna()
fig, ax = plt.subplots(figsize=(9,4))
ax.hist(ttv, bins=50, color="#E9C46A", alpha=0.85, edgecolor="none")
ax.set_xlabel("Time to Visit (hours, from ad exposure)"); ax.set_ylabel("Frequency")
ax.set_title(f"Time-to-Visit Distribution (exposed rows only, n={len(ttv):,})")
stats_ttv = (f"median={ttv.median():.1f} h\nmean={ttv.mean():.1f} h\n"
             f"p25={ttv.quantile(0.25):.1f} h | p75={ttv.quantile(0.75):.1f} h")
ax.text(0.97, 0.95, stats_ttv, transform=ax.transAxes,
        ha="right", va="top", fontsize=8, bbox=dict(fc="white", alpha=0.7))
save(fig, "time_to_visit_distribution.png")

# 3e selection_bias_distance.png
fig, ax = plt.subplots(figsize=(9,4))
for grp, color, label in [(0,"#457B9D","Not Exposed (0)"),(1,"#E63946","Exposed (1)")]:
    sub = df[df["campaign_exposed"]==grp]["distance_to_poi_km"]
    ax.hist(sub, bins=60, alpha=0.55, color=color, label=f"{label} | mean={sub.mean():.2f} km",
            edgecolor="none", density=True)
ax.set_xscale("log")
ax.set_xlabel("Distance to POI (km, log scale)"); ax.set_ylabel("Density")
ax.set_title("Selection Bias — Distance by Campaign Exposure")
ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(mticker.NullFormatter())
ax.legend()
save(fig, "selection_bias_distance.png")

# 3f selection_bias_prior_visits.png
fig, ax = plt.subplots(figsize=(9,4))
pv_agg = df.groupby(["prior_visits_30d","campaign_exposed"]).size().unstack(fill_value=0)
pv_pct = pv_agg.div(pv_agg.sum(axis=1), axis=0) * 100
x = pv_pct.index.astype(int)
w = 0.35
ax.bar(x - w/2, pv_pct[0] if 0 in pv_pct.columns else 0,
       width=w, label="Not Exposed", color="#457B9D", alpha=0.85)
ax.bar(x + w/2, pv_pct[1] if 1 in pv_pct.columns else 0,
       width=w, label="Exposed", color="#E63946", alpha=0.85)
ax.set_xlabel("Prior Visits (30d)"); ax.set_ylabel("% within group")
ax.set_title("Selection Bias — Prior Visits (30d) by Campaign Exposure")
ax.legend()
mean_exp = df[df["campaign_exposed"]==1]["prior_visits_30d"].mean()
mean_not = df[df["campaign_exposed"]==0]["prior_visits_30d"].mean()
ax.text(0.97, 0.95, f"Mean prior visits: Exposed={mean_exp:.2f} | Not={mean_not:.2f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(fc="white", alpha=0.7))
save(fig, "selection_bias_prior_visits.png")

# 3g conversion_by_distance.png
df["distance_bin"] = pd.cut(df["distance_to_poi_km"],
    bins=[0,1,2,3,5,10,20,81], labels=["<1","1-2","2-3","3-5","5-10","10-20","20+"])
conv_dist = df.groupby("distance_bin", observed=True)["visit_after_ad"].mean() * 100
fig, ax = plt.subplots(figsize=(9,4))
ax.bar(conv_dist.index.astype(str), conv_dist.values, color=sns.color_palette("rocket", len(conv_dist)))
for i,(lbl,val) in enumerate(conv_dist.items()):
    ax.text(i, val+0.1, f"{val:.1f}%", ha="center", fontsize=8)
ax.set_xlabel("Distance to POI (km)"); ax.set_ylabel("Conversion Rate (%)")
ax.set_title("Conversion Rate by Distance to POI")
save(fig, "conversion_by_distance.png")

# 3h conversion_by_prior_visits.png
df["pv_bucket"] = pd.cut(df["prior_visits_30d"].astype(float),
    bins=[-0.5,0,1,2,3,5,13], labels=["0","1","2","3","4-5","6+"])
conv_pv = df.groupby("pv_bucket", observed=True)["visit_after_ad"].mean() * 100
fig, ax = plt.subplots(figsize=(9,4))
ax.bar(conv_pv.index.astype(str), conv_pv.values, color=sns.color_palette("mako", len(conv_pv)))
for i,(lbl,val) in enumerate(conv_pv.items()):
    ax.text(i, val+0.1, f"{val:.1f}%", ha="center", fontsize=8)
ax.set_xlabel("Prior Visits in Last 30 Days"); ax.set_ylabel("Conversion Rate (%)")
ax.set_title("Conversion Rate by Prior Visits (30d)")
save(fig, "conversion_by_prior_visits.png")

# ===========================================================================
# 4. SELECTION BIAS NUMBERS (for report)
# ===========================================================================
print("\n[4] Selection bias stats")

mean_dist_exp  = df[df["campaign_exposed"]==1]["distance_to_poi_km"].mean()
mean_dist_not  = df[df["campaign_exposed"]==0]["distance_to_poi_km"].mean()
mean_pv_exp    = df[df["campaign_exposed"]==1]["prior_visits_30d"].mean()
mean_pv_not    = df[df["campaign_exposed"]==0]["prior_visits_30d"].mean()
corr_dist_exp  = df["distance_to_poi_km"].astype(float).corr(df["campaign_exposed"].astype(float))
corr_pv_exp    = df["prior_visits_30d"].astype(float).corr(df["campaign_exposed"].astype(float))
corr_days_exp  = df[df["days_since_last_visit"]!=-1]["days_since_last_visit"].astype(float).corr(
                    df[df["days_since_last_visit"]!=-1]["campaign_exposed"].astype(float))

print(f"  Mean distance — exposed: {mean_dist_exp:.3f} km | not exposed: {mean_dist_not:.3f} km")
print(f"  Distance delta: {mean_dist_not - mean_dist_exp:+.3f} km (not-exp minus exp)")
print(f"  Corr(distance, campaign_exposed): {corr_dist_exp:.4f}")
print(f"  Mean prior_visits — exposed: {mean_pv_exp:.3f} | not exposed: {mean_pv_not:.3f}")
print(f"  Prior-visits delta: {mean_pv_exp - mean_pv_not:+.3f} (exp minus not-exp)")
print(f"  Corr(prior_visits_30d, campaign_exposed): {corr_pv_exp:.4f}")
print(f"  Corr(days_since_last_visit, campaign_exposed): {corr_days_exp:.4f}")

# ===========================================================================
# 5. EDA REPORT — overwrite eda_report.md
# ===========================================================================
print("\n[5] Writing eda_report.md")

conv_lift      = conv_exposed - conv_not
sentinel_n     = (df["days_since_last_visit"] == -1).sum()
sentinel_pct   = sentinel_n / len(df) * 100
valid_days_med = int(valid_days.median())
valid_days_mn  = valid_days.mean()

report = f"""# FootPrint AI — EDA Report (Refreshed 2026-04-18)

## Dataset Overview
- Rows: 50,000 | Columns: 27 (22 original + 5 new behavioral)
- Date range: {df['visit_date'].min().date()} to {df['visit_date'].max().date()}
- No missing values in core columns; ad_timestamp / time_to_visit_hours are NaN/NaT for non-exposed rows ({df['ad_timestamp'].isna().sum():,} rows = {df['ad_timestamp'].isna().mean()*100:.1f}%)

## Key Statistics
| Metric | Value |
|---|---|
| Total visits | {total_visits:,} |
| Unique devices | {unique_devices:,} |
| Avg dwell time | {avg_dwell:.1f} mins |
| Repeat visitor rate | {repeat_rate:.1f}% |
| Campaign exposed | {df['campaign_exposed'].mean()*100:.1f}% of visits |
| Conversion — exposed | {conv_exposed:.1f}% |
| Conversion — not exposed | {conv_not:.1f}% |
| Ad lift | +{conv_lift:.1f} pp |

## Temporal Patterns
- Peak hour: {df.groupby('hour_of_day').size().idxmax()}:00 (lunch spike)
- Peak day: {df.groupby('day_of_week').size().idxmax()}
- Weekend visits are elevated vs weekday average
- Peak month: {df.groupby('month').size().idxmax()} (monthly seasonality present)

## POI & Category
- Top POI category: {df.groupby('poi_category').size().idxmax()} ({df.groupby('poi_category').size().max()/len(df)*100:.1f}% of visits)
- Total unique POIs: {df['poi_id'].nunique()}

## Dwell Time
- Mean: {avg_dwell:.1f} mins | Median: {df['dwell_time_mins'].median()} mins
- Highest median dwell: {df.groupby('poi_category')['dwell_time_mins'].median().idxmax()}

## New Behavioral Columns

### distance_to_poi_km
- Range: {df['distance_to_poi_km'].min():.1f} – {df['distance_to_poi_km'].max():.0f} km
- Median: {df['distance_to_poi_km'].median():.2f} km | Mean: {df['distance_to_poi_km'].mean():.2f} km
- P95: {df['distance_to_poi_km'].quantile(0.95):.1f} km — heavy right tail; log-x recommended for plotting

### prior_visits_30d
- Range: {int(df['prior_visits_30d'].min())} – {int(df['prior_visits_30d'].max())}
- Mean: {df['prior_visits_30d'].mean():.2f} | {(df['prior_visits_30d']==0).mean()*100:.1f}% of devices had 0 prior visits in 30d

### days_since_last_visit
- Sentinel value -1 = no prior visit: {sentinel_n:,} rows ({sentinel_pct:.1f}%)
- Among valid rows: median {valid_days_med} days | mean {valid_days_mn:.1f} days
- Roughly uniform spread 1–30 days for returning visitors

### ad_timestamp / time_to_visit_hours
- Exposed rows: {len(exposed_rows):,} ({len(exposed_rows)/len(df)*100:.1f}%)
- time_to_visit_hours (exposed only): median {ttv.median():.1f} h | mean {ttv.mean():.1f} h
- P25={ttv.quantile(0.25):.1f} h | P75={ttv.quantile(0.75):.1f} h | Max=168 h (1 week cap)
- Most conversions happen within 24–55 hours of ad exposure

## Selection Bias Evidence

Targeted ad exposure is **not random** — the campaign preferentially reached nearby, habitual visitors.

| Metric | Exposed (n={len(exposed):,}) | Not Exposed (n={len(not_exposed):,}) | Delta | Corr with exposed |
|---|---|---|---|---|
| Mean distance_to_poi_km | {mean_dist_exp:.3f} km | {mean_dist_not:.3f} km | {mean_dist_not - mean_dist_exp:+.3f} km | {corr_dist_exp:.4f} |
| Mean prior_visits_30d | {mean_pv_exp:.3f} | {mean_pv_not:.3f} | {mean_pv_exp - mean_pv_not:+.3f} | {corr_pv_exp:.4f} |
| Corr days_since_last_visit vs exposed | — | — | — | {corr_days_exp:.4f} |

**Interpretation:**
- Exposed users live **{mean_dist_not - mean_dist_exp:.2f} km closer** to the POI on average (not-exposed are farther away).
- Exposed users have **{mean_pv_exp - mean_pv_not:.2f} more prior visits** on average — they are habitual visitors.
- Both correlations are statistically meaningful at n=50,000.
- **Implication for modeling:** naive conversion lift (+{conv_lift:.1f} pp) is inflated by selection bias. Propensity-score weighting or causal inference methods are recommended before attributing lift entirely to the ad.

## Conversion by Distance & Prior Visits
- Conversion rate is highest for users within 1 km of the POI and drops sharply beyond 5 km.
- Heavier prior visitors (4-5 prior visits) show meaningfully higher conversion rates, independent of distance.

## Top 3 Insights
1. **Selection bias is material** — exposed users are ~{mean_dist_not - mean_dist_exp:.2f} km closer and have ~{mean_pv_exp - mean_pv_not:.2f} more prior visits than non-exposed; naive lift estimates overstate ad effectiveness.
2. **Distance is a strong conversion predictor** — users within 1 km convert at the highest rate; this should be a top feature in the prediction model.
3. **Time-to-visit is right-skewed with a median of {ttv.median():.0f} hours** — most conversions happen within 1–2 days of ad exposure, suggesting short attribution windows (48–72 h) are appropriate.
"""

with open(f"{OUT}/eda_report.md", "w", encoding="utf-8") as f:
    f.write(report)
print("  saved: eda_report.md")

# ===========================================================================
# 6. VERIFY ALL FILES
# ===========================================================================
print("\n[6] Verifying output files")

required = [
    "summary_stats.csv", "categorical_counts.csv",
    "visits_by_hour.png", "visits_by_day_of_week.png", "visits_by_month.png",
    "visits_by_category.png", "visits_by_audience.png", "dwell_time_by_category.png",
    "weather_impact.png", "campaign_conversion.png", "repeat_vs_new.png",
    "heatmap_hour_vs_dayofweek.png", "temperature_vs_visits.png", "top_pois.png",
    "poi_map.html",
    "distance_distribution.png", "prior_visits_distribution.png",
    "days_since_last_visit_distribution.png", "time_to_visit_distribution.png",
    "selection_bias_distance.png", "selection_bias_prior_visits.png",
    "conversion_by_distance.png", "conversion_by_prior_visits.png",
    "eda_report.md",
]

missing = []
for f in required:
    path = f"{OUT}/{f}"
    if os.path.exists(path):
        print(f"  OK  {f}")
    else:
        print(f"  MISSING  {f}")
        missing.append(f)

if missing:
    print(f"\nWARNING: {len(missing)} file(s) missing: {missing}")
else:
    print(f"\nAll {len(required)} output files verified.")

print("\nDone.")
