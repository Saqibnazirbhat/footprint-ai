# FootPrint AI — Consensus Insight Report

**Date:** 2026-04-19
**Dataset:** `data/clean/foot_traffic.parquet` (50,000 rows × 22 columns, 16,875 unique devices, 2024 calendar year)
**Participants:** temporal-analyst, audience-analyst, devil-advocate
**Role of this report:** capture the findings that survived an adversarial debate and flag the claims that did not.

---

## Executive Summary

- **WHO visits does not predict conversion.** Audience segment is statistically indistinguishable on conversion (χ² p=0.46, range 0.66 pp across 5 segments). Segmentation-based targeting is unjustified by this data.
- **WHEN visits happen is a staffing signal, not a prediction signal.** Lunch (12-14) captures 30.2% of volume and weekends are ~1.6× denser per day, but hourly/daily features contribute r<0.01 to conversion prediction.
- **Campaign exposure is the only large conversion lever** in the dataset (24.87% exposed vs 2.78% unexposed), but assignment is statistically random across segments — the 9× lift has no selection-bias structure and is **not externally valid** as a causal estimate for real-world rollouts.
- **The project's >80% accuracy target is a misleading KPI.** Naive "predict nobody converts" achieves 87.24% accuracy; the tuned model's 81.72% is **5.5 pp worse**. AUC=0.747 is the only honest summary metric.
- **The 'why' in "who visits and why" is not answerable with the current schema** — distance-to-POI, prior-visit count, spend, ad creative, and ad-delivery timestamp are all absent.

---

## Temporal Insights (agreed — attribute to temporal-analyst)

1. **Lunch peak (descriptive only).** The 12-14 window captures 30.2% of all visits (13:00=5,359; 12:00=5,064; 14:00=4,673). Use for staffing and inventory; it does **not** predict who converts (hourly-feature r<0.01 per `model_report.md` §7).
2. **Weekend density vs weekday volume.** Weekends are ~1.6× denser per day (186.8 vs 116.7 daily avg, +60.1% lift), **but weekdays still produce 61.15% of absolute volume** (30,574 vs 19,426). Both framings must travel together — the "weekends dominate" framing alone would mislead a marketer planning weekday campaigns.
3. **Day-part mix.** Afternoon 41.5% / Evening 26.3% / Morning 23.3% / Night 9.0%.
4. **No meaningful seasonality.** Monthly counts range 3,907 (Feb) to 4,318 (Mar); CV=3.0%, March z-score=+1.2. The EDA report's "March peak / seasonal pattern" claim (`eda_report.md` lines 56-57) is a **statistical artifact of n=50,000** (χ² p=1.8e-5 but effect size trivial). The consensus treats monthly volume as flat.
5. **Dwell time is hour-invariant** (means 38.4-40.6 min across all 24 hours; medians ~35). Timing drives *whether* people visit, not *how long* they stay.
6. **Temporal patterns are segment-invariant** (joint with audience-analyst): lunch share, weekend share, and day-part mix spread <1.5 pp across all 5 audience segments. No segment-timing interaction worth modeling.
7. **Meta-caveat:** these are descriptive volume patterns, not predictive signals. Do not market them as predictive capability.

---

## Audience Insights (agreed — attribute to audience-analyst)

1. **Audience segment is NOT a conversion signal** — segment × visit_after_ad χ² p=0.4563. Conversion means: Seniors 13.04%, Students 13.01%, Families 12.95%, Young Professionals 12.43%, Tourists 12.38% (range = 0.66 pp; per-segment n≥4,999). Segmentation-based conversion targeting is unjustified by this data. **This is the strongest honest audience finding in the report.**
2. **Campaign exposure is the only meaningful conversion lever** — exposed 24.87% vs unexposed 2.78% (χ² ≈ 5,424, p≈0). Absolute lift +22.1 pp. Swamps every other audience effect by an order of magnitude.
3. **Repeat-visitor status adds no meaningful lift** — repeat 13.13% vs new 12.61% (χ² p=0.1152). Uniformity across categories (29.9%-30.6%) and segments (29.7%-30.9%) is suspiciously flat; conclusion holds either way: do not build targeting on repeat-visitor status.
4. **Audience mix** — Young Professionals 29.8% / Families 25.0% / Students 20.2% / Seniors 15.0% / Tourists 10.0%. Useful for reach planning, not for conversion prediction.

---

## Critical Caveats (devil-advocate, endorsed by team)

### C1. The >80% accuracy target is measuring the wrong thing
- Positive-class base rate = 12.76% (6,382 / 50,000).
- **Naive-zero baseline accuracy = 87.24%.**
- Tuned LogisticRegression accuracy = 81.72% — **5.5 pp BELOW the naive baseline.**
- The only honest summary metric is **AUC = 0.747** (test) / **0.749** (CV). Precision=0.247, Recall=0.211, F1=0.227.
- **Implication:** the project's "predict with >80% accuracy" target is satisfied by predicting "nobody ever converts" and is therefore a Goodhart-vulnerable KPI. Future work must track AUC, PR-AUC, recall-at-fixed-precision, or lift-at-top-decile instead.

### C2. The 9× ad lift is synthetic and not externally valid
- Campaign exposure is statistically random across audience segments (segment × campaign χ² p=0.1214; exposure rate 44.5-46.6% across all 5 segments).
- Conversion is statistically identical across segments (χ² p=0.4563).
- Real-world ad platforms never randomize targeting. In a real rollout, the observed lift would be **confounded by selection bias** (targeted users are higher-propensity). The 9× is a causally clean point estimate *within this dataset* but behaves as an **upper bound for a randomized rollout and a lower bound versus selection-biased targeting** in the real world.
- Any go-to-market claim of "9× lift" must be validated with an A/B holdout on real traffic.

### C3. Key behavioral signals are generation artifacts, not discovered behavior
- Repeat-visitor rate is ~30% across every segment (29.7-30.9%) and every category (29.9-30.6%). This flatness is too uniform to be natural and reflects the data-generation process, not real user behavior.
- Campaign-exposure rate is similarly uniform across segments.
- Treating these uniformities as "findings" would overstate what the data can tell us.

### C4. Class imbalance requires threshold-aware evaluation for any business use
- The model_report's chosen threshold (0.26) was tuned to hit the ≥80% accuracy constraint. At that threshold, precision=0.247 and recall=0.211 — the model correctly flags **only 269 of 1,276 actual converters** while generating 821 false positives.
- Business cost of FP (wasted ad impression) vs FN (missed conversion) must drive threshold choice in production, not the accuracy constraint.

### C5. Descriptive ≠ predictive
- Many patterns (lunch peak, weekend density, campaign lift) are real *in the describe-stats sense* but contribute <0.01 Pearson r to the prediction target after campaign_exposed is controlled for (per `model_report.md` §7). Stakeholders must distinguish "we measured this" from "we can predict this."

---

## What the Data Does NOT Tell Us (missing variables)

The current 22-column schema cannot answer several questions that a foot-traffic platform would need to address:

| Missing variable | Question we cannot answer |
|---|---|
| Distance from device home / current location to POI | Does proximity drive visit propensity more than audience segment? |
| Prior visit count / visit history per device | Is lifetime frequency a stronger conversion predictor than categorical "is_repeat_visitor"? |
| Ad-delivery timestamp | What is the latency between exposure and visit? Does a 2-hour-old ad convert as well as a 2-day-old ad? |
| Ad creative / campaign metadata | Which creative executions drive the lift? Is the 9× a creative effect or a placement effect? |
| Ad spend / CPM / bid price | What is the ROI of conversion, not just the conversion rate? |
| Competitive POI density in the surrounding area | Is low conversion a propensity issue or a substitution issue (went to a competitor)? |
| Device-level targeting criteria used by the ad platform | Can we model selection bias explicitly and recover a causal lift? |
| Weather forecast at decision time (we only have observed weather) | Is the weather effect behavioral or mechanical? |

Without these, the platform cannot claim to explain *why* people visit — only to describe *whether* and *when*.

---

## Recommended Next Analyses

1. **Replace the accuracy KPI with AUC / PR-AUC / lift-at-top-decile.** Decommission the ">80% accuracy" target; it is mathematically satisfied by the null model. Tie business reporting to the PR curve, not the confusion-matrix diagonal.
2. **Enrich the schema with distance-to-POI and prior-visit-count features.** These are cheap to derive from lat/lng + device_id history and are the two most likely sources of lift above the current AUC ceiling of ~0.75 flagged in `model_report.md` §7.
3. **Run a holdout A/B on real campaign traffic to re-estimate the causal lift.** The 9× number cannot leave the lab without an externally valid replication. Pre-register the analysis plan to avoid reporting bias.
4. **Time-based train/test split for the model.** The current random split does not detect temporal drift (`model_report.md` §7 note 3). Train on Jan-Sep 2024, validate on Oct-Dec 2024, report degradation.
5. **Propensity-modeling track for campaign_exposed.** Since `campaign_exposed` carries ~80% of the model's signal but is only available post-exposure, build a separate upstream model predicting *who should be exposed*, so the downstream conversion model is usable pre-decision.
6. **Segment-level power analysis before any audience-targeting rollout.** Given segment × conversion p=0.46 at n=50,000, estimate the sample size needed to detect a business-meaningful segment-level lift (e.g., ≥2 pp). This likely shows that segmentation is unjustified at any realistic budget.

---

## Debate Log (summary)

- **Challenged:** temporal-analyst's framing of weekend lift (one-sided) and the EDA report's March-peak claim. **Resolved:** dual-framing adopted; March peak flagged as noise-band artifact.
- **Challenged:** audience-analyst's headline choice (9× lift as lead finding). **Resolved:** reordered — flat-conversion-across-segments promoted to #1; 9× repositioned as the "what does work but is synthetic" counterpart.
- **Challenged:** repeat-visitor signal as discovered behavior. **Resolved:** flagged as generation artifact; conclusion preserved but caveated.
- **Challenged:** the project's >80% accuracy target. **Resolved:** team endorses replacement with AUC / PR-AUC as primary KPIs.
- **Challenged:** completeness of schema for causal-"why" claims. **Resolved:** missing-variables table above.
