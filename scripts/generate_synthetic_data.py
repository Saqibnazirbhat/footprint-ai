"""Generate synthetic foot traffic dataset (50,000 rows) for FootPrint AI.

v2 — adds behavioral features and bakes in realistic selection bias:
  - distance_to_poi_km, prior_visits_30d, days_since_last_visit
  - ad_timestamp, time_to_visit_hours
  - campaign_exposed correlated with prior_visits_30d and distance_to_poi_km
    (re-targeting + geo-targeting effects)
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 50_000
OUT = os.path.join("data", "raw", "foot_traffic.csv")

CATEGORIES = ["Retail", "Restaurant", "Gym", "Pharmacy", "Coffee"]
CAT_WEIGHTS = [0.30, 0.28, 0.12, 0.12, 0.18]

POI_NAMES = {
    "Retail":     ["Target", "Walmart", "BestBuy", "Macys", "IKEA", "CostCo"],
    "Restaurant": ["Chipotle", "Olive Garden", "Shake Shack", "Panera", "Sweetgreen", "Dennys"],
    "Gym":        ["Equinox", "Planet Fitness", "LA Fitness", "Orangetheory"],
    "Pharmacy":   ["CVS", "Walgreens", "Rite Aid", "Duane Reade"],
    "Coffee":     ["Starbucks", "Dunkin", "Blue Bottle", "Peets", "Philz"],
}

AUDIENCES = ["Young Professionals", "Families", "Students", "Seniors", "Tourists"]
AUD_WEIGHTS = [0.30, 0.25, 0.20, 0.15, 0.10]

WEATHER = ["Sunny", "Cloudy", "Rainy"]
WEATHER_WEIGHTS = [0.60, 0.30, 0.10]


def build_poi_catalog():
    rows = []
    poi_counter = 1
    for cat in CATEGORIES:
        for name in POI_NAMES[cat]:
            for branch in range(1, 6):
                rows.append({
                    "poi_id": f"POI{poi_counter:05d}",
                    "poi_name": f"{name} #{branch}",
                    "poi_category": cat,
                    "lat": round(float(RNG.uniform(25.0, 48.5)), 5),
                    "lng": round(float(RNG.uniform(-123.0, -71.0)), 5),
                })
                poi_counter += 1
    return pd.DataFrame(rows)


def sample_hour(n):
    hours = np.arange(24)
    weights = np.array([
        0.3, 0.2, 0.2, 0.2, 0.3, 0.5,
        0.8, 1.2, 1.6, 1.8, 2.0, 2.4,
        4.5, 4.8, 4.2, 2.6, 2.4, 3.0,
        3.4, 3.0, 2.2, 1.4, 0.9, 0.5,
    ])
    weights = weights / weights.sum()
    return RNG.choice(hours, size=n, p=weights)


def sample_dates(n):
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-12-31")
    all_dates = pd.date_range(start, end, freq="D")
    weights = np.where(all_dates.dayofweek >= 5, 1.6, 1.0)
    weights = weights / weights.sum()
    idx = RNG.choice(len(all_dates), size=n, p=weights)
    return all_dates[idx]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    print(f"[generate] target rows: {N}  seed: 42")

    poi_catalog = build_poi_catalog()
    print(f"[generate] poi catalog size: {len(poi_catalog)}")

    n_devices = 18_000
    device_ids = np.array([f"DEV{i:07d}" for i in range(1, n_devices + 1)])

    cat_choice = RNG.choice(CATEGORIES, size=N, p=CAT_WEIGHTS)
    cat_to_pool = {c: poi_catalog[poi_catalog["poi_category"] == c].reset_index(drop=True)
                   for c in CATEGORIES}
    poi_rows = []
    for c in cat_choice:
        pool = cat_to_pool[c]
        i = RNG.integers(0, len(pool))
        poi_rows.append(pool.iloc[i])
    poi_df = pd.DataFrame(poi_rows).reset_index(drop=True)

    visit_dates = sample_dates(N)
    hours = sample_hour(N)

    is_repeat = RNG.random(N) < 0.30
    device_assign = np.empty(N, dtype=object)
    repeat_pool = device_ids[: int(n_devices * 0.30)]
    unique_pool = device_ids[int(n_devices * 0.30):]
    device_assign[is_repeat] = RNG.choice(repeat_pool, size=is_repeat.sum())
    device_assign[~is_repeat] = RNG.choice(unique_pool, size=(~is_repeat).sum())

    cat_mean_dwell = {"Retail": 35, "Restaurant": 55, "Gym": 70, "Pharmacy": 12, "Coffee": 22}
    dwell = np.array([
        max(2, int(RNG.normal(cat_mean_dwell[c], cat_mean_dwell[c] * 0.35)))
        for c in poi_df["poi_category"].values
    ])

    weather = RNG.choice(WEATHER, size=N, p=WEATHER_WEIGHTS)
    month_arr = visit_dates.month.values
    seasonal_mean = 45 + 30 * np.sin((month_arr - 4) / 12 * 2 * np.pi)
    temperature = np.clip(RNG.normal(seasonal_mean, 8), 10, 105).round(1)

    audience = RNG.choice(AUDIENCES, size=N, p=AUD_WEIGHTS)

    # ---- NEW behavioral features ----
    # distance_to_poi_km: log-normal so most visits are close, long tail of travel
    distance_to_poi_km = np.round(np.clip(RNG.lognormal(mean=0.9, sigma=0.9, size=N), 0.1, 80.0), 2)

    # prior_visits_30d: Poisson, elevated for repeat visitors
    base_lambda = np.where(is_repeat, 3.2, 0.4)
    prior_visits_30d = RNG.poisson(base_lambda).astype(int)

    # days_since_last_visit: small for repeats, large/NaN for new. Use -1 sentinel for "no prior visit"
    has_prior = prior_visits_30d > 0
    days_since_last = np.full(N, -1, dtype=int)
    # Gamma-ish draw, clipped to 30 days when prior_visits_30d > 0
    draws = np.clip(RNG.gamma(shape=2.0, scale=5.0, size=N), 1, 30).astype(int)
    days_since_last[has_prior] = draws[has_prior]

    # ---- Selection bias in campaign_exposed ----
    # Re-targeting: more prior visits → higher exposure odds.
    # Geo-targeting: closer to POI → higher exposure odds.
    logit = (
        -1.0                                              # baseline (~27% when all else 0)
        + 0.35 * np.minimum(prior_visits_30d, 10)         # retarget boost, capped
        - 0.08 * distance_to_poi_km                        # geo decay
    )
    p_exposed = sigmoid(logit)
    campaign_exposed = (RNG.random(N) < p_exposed).astype(int)

    # ---- Conversion depends on exposure AND intrinsic demand signals ----
    # Real lift still ~25% among exposed, but now correlated with behavioral features.
    conv_logit = (
        -3.6
        + 1.8 * campaign_exposed
        + 0.20 * np.minimum(prior_visits_30d, 10)
        - 0.04 * distance_to_poi_km
    )
    p_conv = sigmoid(conv_logit)
    visit_after_ad = (RNG.random(N) < p_conv).astype(int)

    # ---- ad_timestamp and time_to_visit_hours ----
    # Ad served between 1 and 168 hours (1 week) before the visit for exposed rows.
    # Non-exposed rows have no ad → NaT timestamp and NaN time_to_visit_hours.
    visit_ts = pd.to_datetime(visit_dates) + pd.to_timedelta(hours, unit="h")
    time_to_visit_hours = np.full(N, np.nan)
    exposed_mask = campaign_exposed == 1
    # Shorter delay for converters (hotter lead), longer for non-converters.
    delay_mean = np.where(visit_after_ad == 1, 12.0, 48.0)
    delays = np.clip(RNG.exponential(scale=delay_mean), 1, 168)
    time_to_visit_hours[exposed_mask] = delays[exposed_mask].round(1)
    ad_timestamp_all = visit_ts - pd.to_timedelta(delays, unit="h")
    ad_timestamp = pd.Series(ad_timestamp_all)
    ad_timestamp[~exposed_mask] = pd.NaT

    df = pd.DataFrame({
        "visit_id": [f"V{i:08d}" for i in range(1, N + 1)],
        "device_id": device_assign,
        "poi_id": poi_df["poi_id"].values,
        "poi_name": poi_df["poi_name"].values,
        "poi_category": poi_df["poi_category"].values,
        "lat": poi_df["lat"].values,
        "lng": poi_df["lng"].values,
        "visit_date": visit_dates.strftime("%Y-%m-%d"),
        "hour_of_day": hours,
        "dwell_time_mins": dwell,
        "day_of_week": visit_dates.day_name(),
        "is_repeat_visitor": is_repeat.astype(int),
        "audience_segment": audience,
        "weather": weather,
        "temperature_f": temperature,
        "campaign_exposed": campaign_exposed,
        "visit_after_ad": visit_after_ad,
        # new:
        "distance_to_poi_km": distance_to_poi_km,
        "prior_visits_30d": prior_visits_30d,
        "days_since_last_visit": days_since_last,
        "ad_timestamp": ad_timestamp.values,
        "time_to_visit_hours": time_to_visit_hours,
    })

    df.to_csv(OUT, index=False)
    print(f"[generate] wrote {len(df):,} rows x {df.shape[1]} cols -> {OUT}")
    print(f"[generate] size: {os.path.getsize(OUT)/1_048_576:.2f} MB")

    print("[generate] category mix:")
    print(df["poi_category"].value_counts(normalize=True).round(3).to_string())

    print("[generate] exposure rate:", round(df["campaign_exposed"].mean(), 3))
    print("[generate] conv rate exposed:",
          round(df.loc[df["campaign_exposed"] == 1, "visit_after_ad"].mean(), 3))
    print("[generate] conv rate unexposed:",
          round(df.loc[df["campaign_exposed"] == 0, "visit_after_ad"].mean(), 3))

    print("[generate] selection-bias checks:")
    print("  mean prior_visits_30d | exposed=1:",
          round(df.loc[df["campaign_exposed"] == 1, "prior_visits_30d"].mean(), 3))
    print("  mean prior_visits_30d | exposed=0:",
          round(df.loc[df["campaign_exposed"] == 0, "prior_visits_30d"].mean(), 3))
    print("  mean distance_to_poi_km | exposed=1:",
          round(df.loc[df["campaign_exposed"] == 1, "distance_to_poi_km"].mean(), 3))
    print("  mean distance_to_poi_km | exposed=0:",
          round(df.loc[df["campaign_exposed"] == 0, "distance_to_poi_km"].mean(), 3))

    corr_priors = df[["campaign_exposed", "prior_visits_30d"]].corr().iloc[0, 1]
    corr_dist = df[["campaign_exposed", "distance_to_poi_km"]].corr().iloc[0, 1]
    print(f"  corr(campaign_exposed, prior_visits_30d) = {corr_priors:.3f}")
    print(f"  corr(campaign_exposed, distance_to_poi_km) = {corr_dist:.3f}")


if __name__ == "__main__":
    main()
