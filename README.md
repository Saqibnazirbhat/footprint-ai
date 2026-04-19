# FootPrint AI

![Status](https://img.shields.io/badge/status-active-success)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![ML](https://img.shields.io/badge/ROC--AUC-0.839-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
![Built with](https://img.shields.io/badge/built%20with-Claude%20Code-purple)

FootPrint AI is a location intelligence platform that moves beyond **measuring where people went** toward **predicting where they will go next**. It ingests raw foot traffic data, runs a full EDA pass, trains a gradient-boosted prediction model, and renders an interactive HTML dashboard — all orchestrated by a team of specialized Claude Code subagents collaborating through a single `/go` command.

---

## Inspired By

This project is inspired by **GroundTruth's** strategic pivot from pure location *measurement* to **predictive location intelligence** following the **ZeroToOne.AI acquisition**. The acquisition signaled an industry-wide shift: raw foot traffic counts are a commodity, but *forecasting* human movement patterns is where the real value lives. FootPrint AI is a working, end-to-end realization of that thesis — built small, but built right.

---

## Architecture

```
                    ┌─────────────────────────────┐
                    │   Raw CSV (foot_traffic)    │
                    │      50,000 × 22            │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │      @data-engineer         │
                    │  clean • normalize • enrich │
                    │        → parquet            │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │       @eda-analyst          │
                    │   summary • distributions   │
                    │    22 charts → outputs/     │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │    @prediction-modeler      │
                    │   feature eng • GBM train   │
                    │     ROC-AUC 0.839           │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │    @dashboard-builder       │
                    │    interactive HTML +       │
                    │        Plotly.js            │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │    Agent Team Debate        │
                    │  critique • validate • ship │
                    └─────────────────────────────┘
```

---

## Key Results

| Metric                    | Value                              |
| ------------------------- | ---------------------------------- |
| Dataset size              | **50,000 rows × 22 columns**       |
| Model ROC-AUC             | **0.839**                          |
| PR-AUC vs. naive baseline | **4.9×**                           |
| EDA artifacts produced    | **22 charts**                      |
| Selection bias            | **surfaced and visualized**        |

The model beats a naive baseline by **~5× on PR-AUC** and the EDA pass explicitly surfaces selection bias in the sampling frame — a finding a naive training run would have silently absorbed.

---

## Project Structure

```
footprint-ai/
├── CLAUDE.md                 # Project instructions for Claude Code
├── README.md
├── pipeline_clean.py         # Data engineering entrypoint
├── run_eda.py                # EDA entrypoint
├── data/
│   ├── raw/
│   │   └── foot_traffic.csv
│   ├── clean/
│   │   └── foot_traffic.parquet
│   └── outputs/              # Charts, tables, reports
├── models/                   # Trained model artifacts
├── dashboard/                # Interactive HTML dashboard
├── notebooks/                # Exploratory work
├── scripts/                  # Utility scripts
└── logs/                     # Pipeline run logs
```

---

## How to Run

**1. Clone and install**

```bash
git clone https://github.com/<your-username>/footprint-ai.git
cd footprint-ai
pip install -r requirements.txt
```

**2. Place the raw dataset**

```bash
# drop your CSV here
data/raw/foot_traffic.csv
```

**3. Run the full pipeline**

Inside Claude Code, run the skill:

```
/go
```

This orchestrates `@data-engineer → @eda-analyst → @prediction-modeler → @dashboard-builder` end to end.

**4. Or run stages manually**

```bash
python pipeline_clean.py     # clean + enrich → parquet
python run_eda.py            # EDA + 22 charts
# then invoke @prediction-modeler and @dashboard-builder
```

**5. Open the dashboard**

```bash
open dashboard/index.html
```

---

## Built With

- **Python 3.11+**
- **pandas** & **pyarrow** — data wrangling and columnar storage
- **scikit-learn** — modeling and evaluation
- **matplotlib** & **seaborn** — static charts
- **plotly** — interactive visualizations
- **Claude Code** — agentic orchestration

---

## Workflow

FootPrint AI is built using **Boris Cherny's Claude Code agentic workflow**, which treats complex engineering work as a coordinated effort across specialized agents rather than one monolithic model pass:

- **Subagents** — each pipeline stage is a dedicated agent (`@data-engineer`, `@eda-analyst`, `@prediction-modeler`, `@dashboard-builder`) with a narrow, well-defined scope. Small context, sharp instructions, better output.
- **Agent teams** — agents hand off artifacts to each other and critique results in a debate pass before shipping, surfacing issues (like selection bias) that a single-pass run would miss.
- **`/go` skill** — one command runs the full pipeline end to end, making the whole system reproducible and demo-ready.
- **`CLAUDE.md`** — a single source of truth for project goals, dataset paths, stack, and rules. Every agent reads it on invocation, so behavior stays consistent across runs.
- **Effort levels** — tasks are routed at the appropriate compute level, reserving deep reasoning for modeling and review while keeping routine steps fast and cheap.

The result: a small team of focused agents ships a production-shaped analytics pipeline faster than a single generalist model could.

---

## License

Released under the **MIT License**. See [`LICENSE`](LICENSE) for details.
