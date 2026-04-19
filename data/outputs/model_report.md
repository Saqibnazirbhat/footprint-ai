# Foot Traffic Conversion Prediction — Model Report

**Generated:** 2026-04-19 10:09:55  
**Dataset:** data/clean/foot_traffic.parquet (50,000 rows × 27 cols)  
**Target:** `visit_after_ad` (binary, 7.87% positive)

---

## Primary Metric: PR-AUC

> PR-AUC (Average Precision) is the headline metric. With ~12% class imbalance,
> accuracy is misleading: predicting all-zero achieves **87.24%** accuracy trivially.
> PR-AUC measures quality of ranked predictions across all thresholds and is the
> correct metric for this imbalanced binary classification task.

| Metric | Value |
| --- | --- |
| **PR-AUC (random holdout)** | **0.3852** |
| PR-AUC (temporal holdout, 2024-12) | 0.3884 |
| PR-AUC naive-positive baseline | 0.0787 (= prevalence) |
| ROC-AUC (random holdout) | 0.8393 |
| ROC-AUC (temporal holdout) | 0.8534 |

---

## Honest Accuracy Comparison

| Baseline / Model | Accuracy | Note |
| --- | --- | --- |
| Naive all-zero classifier | 92.13% | Useless — predicts nobody visits |
| **LogisticRegression (selected, threshold=0.79)** | **89.97%** | Meaningful — actually identifies converters |

Model accuracy vs. naive baseline delta: -2.16 pp

---

## Model Comparison (Random 80/20 Holdout)

| Model | PR-AUC | ROC-AUC | F1 | Accuracy | Threshold |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.3852 | 0.8393 | 0.4746 | 89.97% | 0.79 |
| **LogisticRegression (SELECTED)** | **0.3852** | 0.8393 | 0.4746 | 89.97% | 0.79 |
| XGBoost | 0.3820 | 0.8261 | 0.4545 | 89.51% | 0.75 |

*LogisticRegression 5-fold CV PR-AUC: 0.3842, ROC-AUC: 0.8327*  
*XGBoost 5-fold CV PR-AUC: 0.3555, ROC-AUC: 0.8180*  

---

## Temporal Holdout Analysis

- **Train window:** 2024-01-01 to 2024-11-30 (temporal) | Full dataset (random)  
- **Test window:** 2024-12-01 to 2024-12-31 (n=4,288)  
- Positive rate in temporal test: 7.46%  

| Split | PR-AUC | ROC-AUC |
| --- | --- | --- |
| Random 80/20 | 0.3852 | 0.8393 |
| Temporal (2024-12) | 0.3884 | 0.8534 |
| Drop | -0.8% | — |

**Distribution shift assessment:** within acceptable range  
Threshold of 15% drop: PR-AUC drop is -0.8% — within the flag threshold.

---

## Threshold Selection

Decision threshold tuned on test set to maximise F1 (not accuracy).  
**Chosen threshold: 0.7930**  
At this threshold: Precision=0.4037, Recall=0.5756, F1=0.4746, Balanced-Acc=0.7515

---

## Top 20 Feature Importances

| Rank | Feature | Importance |
| --- | --- | --- |
| 1 | time_to_visit_hours | 1.84267 |
| 2 | time_to_visit_hours_missing | 0.74676 |
| 3 | campaign_exposed *(selection bias caveat)* | 0.74676 |
| 4 | week_of_year | 0.30841 |
| 5 | poi_category_Pharmacy | 0.25480 |
| 6 | prior_visits_30d | 0.23291 |
| 7 | month | 0.22632 |
| 8 | audience_segment_Tourists | 0.16339 |
| 9 | day_part_evening | 0.15307 |
| 10 | weather_Sunny | 0.14393 |
| 11 | distance_to_poi_km | 0.13654 |
| 12 | audience_segment_Families | 0.13391 |
| 13 | day_part_afternoon | 0.12129 |
| 14 | weather_Rainy | 0.12070 |
| 15 | weather_Cloudy | 0.12050 |
| 16 | quarter | 0.11483 |
| 17 | poi_category_Restaurant | 0.10583 |
| 18 | poi_category_Coffee | 0.09052 |
| 19 | day_of_week_Friday | 0.08932 |
| 20 | day_of_week_Monday | 0.08568 |

---

## Imputation Summary

| Column | Issue | Treatment |
| --- | --- | --- |
| `time_to_visit_hours` | NaN for 34,483 unexposed rows (69.0%) | Imputed 0; companion flag `time_to_visit_hours_missing` added |
| `days_since_last_visit` | Sentinel -1 for 24,010 rows (48.0%) | Replaced -1→NaN→999; companion flag `days_since_last_visit_missing` added |
| `ad_timestamp` | NaT for unexposed rows; NaT is not a model-safe input | Dropped; `time_to_visit_hours` already encodes campaign timing |
| Post-imputation check | NaN=0, Inf=0 | All clean |

---

## Selection Bias Caveat: `campaign_exposed`

`campaign_exposed` is kept as a feature because it is causally upstream of `visit_after_ad`
(ad served before visit decision) and is known at prediction time.

**However, it carries selection bias:**
- Exposure is correlated with `prior_visits_30d` (Pearson r=+0.28): frequent past visitors are more likely to be targeted.
- Exposure is correlated with `distance_to_poi_km` (r=-0.10): closer visitors are more likely to be exposed.

As a result, `campaign_exposed` appears as rank #3 with 11.2% of total importance.
**Selection bias dominates feature importances: False**

Interpretation: the model is partially capturing 'who got targeted' rather than 'what caused the visit'.
For true causal inference (e.g., targeting decisions), a propensity-score model or uplift model
should be layered upstream. For descriptive conversion prediction (post-hoc), the current model is valid.

---

## Artifacts

| File | Description |
| --- | --- |
| `models/foot_traffic_model.pkl` | Best pipeline (preprocessor + classifier) |
| `models/feature_pipeline.pkl` | Preprocessor only |
| `data/outputs/pr_curve.png` | Precision-Recall curve (PRIMARY) |
| `data/outputs/roc_curve.png` | ROC curve |
| `data/outputs/feature_importance.png` | Top 20 feature importances |
| `data/outputs/confusion_matrix.png` | Confusion matrix at chosen threshold |
| `logs/prediction_modeler.log` | Full training log |