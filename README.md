# Enterprise Claims Decision Support Platform (ECDSP)

A production-style decision-support platform simulating how a healthcare
payer/PBM would support underwriting, pricing, forecasting, fraud
detection, and executive decision-making — built end-to-end: PostgreSQL
star schema warehouse, production ETL, four validated ML models, a
scenario-simulation engine, a FastAPI backend, and a Streamlit executive
dashboard.

**All data in this project is synthetic, generated with documented,
injected ground truth.** No real member, provider, or claims data is used
or represented anywhere. See [Data & Ground Truth](#data--ground-truth)
below for why, and exactly what's verifiable.

---

## The Business Problem

A health plan or PBM's decision-support function is asked two different
kinds of questions on a recurring basis, and most internal tooling only
answers one of them well:

1. **"What's happening?"** — monitoring: current cost trends, risk
   concentration, fraud exposure, readmission rates. Usually served fine
   by a BI dashboard sitting on top of a data warehouse.
2. **"What happens if?"** — scenario and forecast: the financial and risk
   impact of a volume change, a drug price shift, a reimbursement policy
   change, or a fraud spike. Usually a slow, manual process — a
   spreadsheet model rebuilt for each ask, disconnected from whatever
   warehouse and models already know what's happening today.

Most internal tools -- and most portfolio projects -- build one of these
well and treat the other as an afterthought. This platform is built so
the **same warehouse and the same trained models answer both**: the
scenario engine doesn't reconstruct its own baseline from scratch, it
queries the real 2025 data and calls the same fraud/risk/forecast models
already serving the monitoring dashboard (`ARCHITECTURE.md` Section 2's
single-source-of-truth design). That's the actual solution to the actual
problem, not just an engineering nicety.

| Business Question | Answered By |
|---|---|
| "What's our current cost and risk exposure?" | Executive Overview page, `/dashboard` endpoint |
| "Which claims look fraudulent right now?" | Fraud detection model, `/fraud` endpoint |
| "Which members are likely to be high-cost next year?" | Prospective risk scoring model, `/risk/{member_id}` endpoint |
| "Are we going to see more readmissions, and for whom?" | Readmission prediction model, tied to risk tier and chronic conditions |
| "What's our cost trajectory over the next N months?" | Cost forecasting model, `/forecast` endpoint |
| "What happens to our bottom line if claim volume jumps 15%, drug prices rise, or reimbursement changes?" | Scenario engine (the platform's centerpiece), `/scenario` endpoint |

---

## Problems Caught and Fixed Along the Way

Not a clean build — and the record of catching problems is part of what
makes this project's claims defensible. Full detail linked, not repeated:

- **Readmission ground truth was initially unlearnable** — assigned
  uniformly at random, producing identical ~12% rates across every risk
  tier (verified, not assumed). Fixed by weighting injection to risk tier
  and chronic-diagnosis status. → [Data & Ground Truth](#data--ground-truth)
- **Risk scoring's target had zero correlation with its own features** —
  a member's past cost predicted their future cost at r=0.0035. Fixed by
  adding persistent per-member cost propensity to the data generator. →
  [Data & Ground Truth](#data--ground-truth)
- **A live dashboard crash** (`st.dataframe` + a deprecated Streamlit
  parameter) caught from a real screenshot, root-caused, fixed, and
  re-verified against the exact failure scenario, not just re-tested
  generically. → [DEPLOYMENT.md](DEPLOYMENT.md)
- **XGBoost segfaults on this dev machine** — three real fix attempts,
  none fully resolved it, so every model uses CatBoost + LightGBM instead,
  documented rather than hidden. → [Documented Limitations](#documented-limitations)
- **Naive ensemble averaging underperformed the stronger single model**,
  independently, in three different models (fraud, readmission, risk
  scoring) — a real, repeated finding, not a one-off. →
  [Documented Limitations](#documented-limitations)

---

## Quick Start

**Option A — Docker Compose (fastest, least manual setup):**
```bash
cd docker
docker compose up -d postgres          # start the database first
docker compose run --rm etl            # generate data, load it, train all 4 models (one-time)
docker compose up -d api dashboard     # start the API and dashboard
```
Dashboard: http://localhost:8501 · API docs: http://localhost:8000/docs

> **Verified end-to-end**, including a real build from a clean state: image
> builds succeeded, Postgres/API/dashboard healthchecks all passed, the ETL
> service generated data with the same injected ground truth rates seen
> throughout development, all four models trained inside the container, and
> the dashboard rendered correctly against the fully containerized API --
> including catching and fixing a real `st.dataframe` width crash in the
> process (see [DEPLOYMENT.md](DEPLOYMENT.md)).

**Option B — Local Python (what this project was actually developed and verified against):**
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Database
psql -U postgres -c "CREATE DATABASE ecdsp;"
psql -U postgres -d ecdsp -f sql/01_schema.sql
psql -U postgres -d ecdsp -f sql/02_scd2_functions.sql
psql -U postgres -d ecdsp -f sql/03_views.sql

# 2. Data + models
cd etl && python3 generate_synthetic_data.py --scale small --out ../data
export ECDSP_DB_HOST=localhost ECDSP_DB_PORT=5432 ECDSP_DB_NAME=ecdsp ECDSP_DB_USER=postgres ECDSP_DB_PASSWORD=<yours>
python3 load_data.py --data-dir ../data
cd ../models && python3 train_all.py --data-dir ../data

# 3. API (leave running in its own terminal)
cd ../api && uvicorn main:app --reload --port 8000

# 4. Dashboard (separate terminal, leave running)
cd ../dashboard && streamlit run app.py
```

---

## Architecture

```
Synthetic Data Generator → ETL (validate/dedupe/quarantine) → PostgreSQL
Star Schema (9 dims + partitioned fact table, SCD Type 2, materialized
views, recursive CTE, stored functions)
        |
Four ML Models (CatBoost + LightGBM ensembles, MLflow-tracked, SHAP-explained)
        |
Scenario Engine (deterministic elasticity model + Monte Carlo uncertainty)
        |
FastAPI Backend (6 endpoints, single source of truth)
        |
Streamlit Dashboard (5 pages, calls the API exclusively)
```

Full design rationale, every technology choice, and the original
pre-implementation architecture review: [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Screenshots

**Executive Overview**
![Executive Overview](images/executive-overview.png)

**Scenario Analysis** — the "what happens if..." decision-support engine
![Scenario Analysis](images/scenario-analysis.png)

**Risk & Forecast**
![Risk & Forecast](images/risk-forecast.png)

**Fraud & Claims Quality**
![Fraud & Claims Quality](images/fraud-claims-quality.png)

**Executive Summary**
![Executive Summary](images/executive-summary.png)

---

## What's Actually Built

| Phase | Contents | Status |
|---|---|---|
| 1 — Data Foundation | Star schema (`sql/01_schema.sql`), synthetic data generator with injected ground truth (`etl/generate_synthetic_data.py`), ETL loader with validation/dedup/quarantine (`etl/load_data.py`) | Verified on live Postgres |
| 2 — SQL Layer | SCD Type 2 stored functions (`sql/02_scd2_functions.sql`), materialized view, recursive CTE, window-function analytics (`sql/03_views.sql`) | Verified on live Postgres |
| 3 — Decision Science | Cost forecasting, fraud detection, readmission prediction, prospective risk scoring (`models/*.py`) | All 4 verified against injected ground truth |
| 4 — Scenario Engine | "What happens if..." simulator with Monte Carlo uncertainty (`scenario/scenario_engine.py`) | Verified across 4 scenario types |
| 5 — API | 6 FastAPI endpoints, model persistence via joblib (`api/main.py`, `models/train_all.py`) | All 6 endpoints tested live |
| 6 — Dashboard | 5-page Streamlit executive UI (`dashboard/app.py`) | Verified headlessly + live |
| 7 — Documentation | This README, Docker Compose, deployment guide | Fully verified, including a clean-state Docker build |

---

## Data & Ground Truth

Real healthcare claims data cannot legally or ethically be used for a
portfolio project. This project's synthetic data generator
(`etl/generate_synthetic_data.py`) takes a different approach than most
synthetic-data projects: it **injects known, documented ground truth**,
so every model's evaluation is a check against a *true* answer, not just
an internally-consistent metric.

| Signal | Target | Mechanism |
|---|---|---|
| Fraud rate | 1.5% of claims | Abnormally high billed amount relative to claim-type peers |
| Readmission rate | 12% of index admissions | Risk-weighted by member risk tier and chronic-diagnosis status (not uniform-random -- see below) |
| Annual cost trend | 6% YoY | Time-based drift multiplier on claim amounts |
| Member cost persistence | N/A (structural) | Persistent per-member cost propensity, correlated with risk tier |

**Two real modeling gaps were caught and fixed during development, not
before:**
1. The readmission ground truth was initially assigned uniformly at
   random -- verified to produce *zero* usable signal (same ~12% rate
   across every risk tier). Fixed by weighting injection by risk tier and
   chronic-diagnosis status; verified the fix produced a realistic,
   learnable gradient (7.7% to 26.5% across risk tiers).
2. The risk scoring model's target (a member's future cost) initially had
   **zero correlation** with a member's own past cost (0.0035), because
   claims were assigned to members independently at random. Fixed by
   adding persistent per-member cost propensity; verified correlation
   rose to 0.73-0.83.

Both are documented here because a resume line claiming "prospective risk
model, R2=0.71" is a materially different claim if the underlying data
had no learnable structure to begin with -- and catching that before
shipping, not after, is the actual point of this project.

---

## Documented Limitations

Stated plainly, not buried:

- **Fraud detection precision is low** (~10-27% depending on threshold) --
  expected at this class imbalance (1.5% prevalence) with claim-amount-only
  features; real fraud detection needs behavioral/provider-pattern
  features this synthetic dataset doesn't model.
- **Cost forecasting is noisy at small data scale** -- the "small" scale
  config (500 members) has month-to-month cost variance comparable in
  magnitude to the injected trend signal itself; verified this resolves
  at "full" scale (5,000 members) via law-of-large-numbers averaging.
- **Naive ensemble averaging isn't automatically better** -- observed
  three separate times across different models (fraud, readmission, risk
  scoring) that a single stronger model (usually CatBoost) beats a naive
  average with a weaker model (usually LightGBM). Documented, not hidden.
- **XGBoost is absent from every model** -- segfaults on this project's
  development machine due to a libomp/MKL conflict that persisted through
  three separate fix attempts (Homebrew reinstall, conda-forge build,
  `KMP_DUPLICATE_LIB_OK` workaround). CatBoost + LightGBM ensembles used
  throughout instead. Full story in `models/fraud_detection.py`'s docstring.

---

## Repository Structure

```
ecdsp/
|-- ARCHITECTURE.md          # Pre-implementation design document
|-- sql/                     # Schema, SCD2 functions, views
|-- etl/                     # Synthetic data generator + loader
|-- models/                  # 4 ML models + training orchestrator
|-- scenario/                # What-if scenario engine
|-- api/                     # FastAPI backend
|-- dashboard/                # Streamlit frontend
|-- docker/                  # Docker Compose + Dockerfiles
|-- data/                    # Generated CSVs (gitignored, regenerable)
```

## Tech Stack

PostgreSQL 16, Python 3.11, pandas/numpy, scikit-learn, CatBoost,
LightGBM, Prophet, MLflow, SHAP, FastAPI, Streamlit, Plotly,
Docker Compose