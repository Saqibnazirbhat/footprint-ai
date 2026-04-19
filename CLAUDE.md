# FootPrint AI — Location Intelligence Platform

## Project Goal
Build a predictive foot traffic analytics platform.
Move beyond measuring where people went toward predicting
where they will go next, with >80% accuracy.

## Dataset
- Raw: data/raw/foot_traffic.csv
- Clean: data/clean/foot_traffic.parquet
- Outputs: data/outputs/

## Stack
- Python 3.11+
- pandas, pyarrow, scikit-learn
- matplotlib, seaborn, plotly

## Subagents
- @data-engineer → ingest + clean raw CSV → parquet
- @eda-analyst → EDA + charts + summary stats
- @prediction-modeler → ML model, target >80% accuracy
- @dashboard-builder → interactive HTML dashboard

## Rules
- Never modify raw data
- Always log row counts before and after cleaning
- Save all charts to data/outputs/
- Verify every output file exists before finishing

## Common Commands
- Full pipeline: /go
- Data check: use @data-engineer to verify
- Rebuild dashboard: use @dashboard-builder