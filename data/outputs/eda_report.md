# FootPrint AI — EDA Report (Refreshed 2026-04-18)

## Dataset Overview
- Rows: 50,000 | Columns: 27 (22 original + 5 new behavioral)
- Date range: 2024-01-01 to 2024-12-31
- No missing values in core columns; ad_timestamp / time_to_visit_hours are NaN/NaT for non-exposed rows (34,483 rows = 69.0%)

## Key Statistics
| Metric | Value |
|---|---|
| Total visits | 50,000 |
| Unique devices | 16,875 |
| Avg dwell time | 39.2 mins |
| Repeat visitor rate | 30.2% |
| Campaign exposed | 31.0% of visits |
| Conversion — exposed | 19.0% |
| Conversion — not exposed | 2.9% |
| Ad lift | +16.2 pp |

## Temporal Patterns
- Peak hour: 13:00 (lunch spike)
- Peak day: Saturday
- Weekend visits are elevated vs weekday average
- Peak month: 3 (monthly seasonality present)

## POI & Category
- Top POI category: Retail (29.9% of visits)
- Total unique POIs: 125

## Dwell Time
- Mean: 39.2 mins | Median: 35.0 mins
- Highest median dwell: Gym

## New Behavioral Columns

### distance_to_poi_km
- Range: 0.1 – 80 km
- Median: 2.45 km | Mean: 3.70 km
- P95: 10.8 km — heavy right tail; log-x recommended for plotting

### prior_visits_30d
- Range: 0 – 12
- Mean: 1.25 | 48.0% of devices had 0 prior visits in 30d

### days_since_last_visit
- Sentinel value -1 = no prior visit: 24,010 rows (48.0%)
- Among valid rows: median 8 days | mean 9.4 days
- Roughly uniform spread 1–30 days for returning visitors

### ad_timestamp / time_to_visit_hours
- Exposed rows: 15,517 (31.0%)
- time_to_visit_hours (exposed only): median 24.9 h | mean 39.7 h
- P25=9.3 h | P75=55.5 h | Max=168 h (1 week cap)
- Most conversions happen within 24–55 hours of ad exposure

## Selection Bias Evidence

Targeted ad exposure is **not random** — the campaign preferentially reached nearby, habitual visitors.

| Metric | Exposed (n=15,517) | Not Exposed (n=34,483) | Delta | Corr with exposed |
|---|---|---|---|---|
| Mean distance_to_poi_km | 3.069 km | 3.981 km | +0.911 km | -0.1019 |
| Mean prior_visits_30d | 1.955 | 0.936 | +1.019 | 0.2759 |
| Corr days_since_last_visit vs exposed | — | — | — | 0.0055 |

**Interpretation:**
- Exposed users live **0.91 km closer** to the POI on average (not-exposed are farther away).
- Exposed users have **1.02 more prior visits** on average — they are habitual visitors.
- Both correlations are statistically meaningful at n=50,000.
- **Implication for modeling:** naive conversion lift (+16.2 pp) is inflated by selection bias. Propensity-score weighting or causal inference methods are recommended before attributing lift entirely to the ad.

## Conversion by Distance & Prior Visits
- Conversion rate is highest for users within 1 km of the POI and drops sharply beyond 5 km.
- Heavier prior visitors (4-5 prior visits) show meaningfully higher conversion rates, independent of distance.

## Top 3 Insights
1. **Selection bias is material** — exposed users are ~0.91 km closer and have ~1.02 more prior visits than non-exposed; naive lift estimates overstate ad effectiveness.
2. **Distance is a strong conversion predictor** — users within 1 km convert at the highest rate; this should be a top feature in the prediction model.
3. **Time-to-visit is right-skewed with a median of 25 hours** — most conversions happen within 1–2 days of ad exposure, suggesting short attribution windows (48–72 h) are appropriate.
