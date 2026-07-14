# Enterprise Claims Decision Support Platform (ECDSP)
### Architecture Design Document — Pre-Implementation Review

---

## 0. One Non-Negotiable Ground Rule

**All data in this project is synthetic.** Real healthcare claims data containing real member information does not exist in a form you can legally or ethically use for a portfolio project (HIPAA). This is not a limitation to hide — it's a design decision to state on page one of the README, the same way the Incrementality/MMM project discloses its synthetic data up front. Two acceptable paths, decided in Phase 1:

- **Option A — Fully synthetic, self-generated.** You control every distribution and can inject known ground truth (e.g., a known fraud rate, a known readmission rate) that your models are then validated against — this is actually a *stronger* portfolio story than real data, because you can prove your models recover the true signal, exactly like the MMM project's validation-against-known-truth pattern.
- **Option B — CMS DE-SynPUF.** A real, publicly released, legally usable synthetic Medicare claims dataset (CMS's own synthetic public-use files). More "realistic" in distribution, less control over ground truth.

**Recommendation: Option A.** It lets you replicate the MMM project's strongest differentiator — provable validation against known truth — across an entire platform, not just one causal-inference project. This becomes a throughline across your portfolio: *"I validate my models against ground truth before I trust them."* That's a repeatable, memorable interview story.

---

## 1. Business Problem Framing

A PBM/health plan's decision-support function has to answer two kinds of questions on a recurring basis:

1. **"What's happening?"** — descriptive/monitoring: cost trends, risk distribution, fraud exposure, readmission rates.
2. **"What happens if?"** — scenario/forecast: the effect of a volume change, a drug price shift, a reimbursement policy change, or a fraud spike on financial and risk outcomes.

Most portfolio projects answer question 1 in isolation (a dashboard) or question 2 in isolation (a forecasting notebook). The differentiator here is a **single platform where the scenario engine is built on top of the same warehouse and the same trained models that power the monitoring dashboard** — because that's how it actually has to work in production: you can't simulate "claim volume +15%" against a system that doesn't already know what claim volume, cost, and risk look like today.

---

## 2. System Architecture

```
                        ┌─────────────────────────┐
                        │   Synthetic Data Gen     │
                        │  (Faker + statistical    │
                        │   distributions, seeded, │
                        │   documented ground truth)│
                        └────────────┬─────────────┘
                                     │
                                     ▼
                        ┌─────────────────────────┐
                        │   ETL Pipeline (Python)  │
                        │  validate → stage →      │
                        │  load → SCD2 merge →     │
                        │  quarantine on failure    │
                        └────────────┬─────────────┘
                                     │
                                     ▼
                  ┌──────────────────────────────────┐
                  │     PostgreSQL Data Warehouse      │
                  │   Star schema (facts + dims)       │
                  │   Views, matviews, functions,      │
                  │   partitioning, indexing            │
                  └──────┬───────────────────┬────────┘
                         │                   │
                         ▼                   ▼
          ┌───────────────────────┐  ┌──────────────────────┐
          │  Decision Science      │  │  Scenario Engine       │
          │  Layer (models)        │  │  (wraps models +       │
          │  risk / readmit /      │  │  deterministic +       │
          │  fraud / forecast      │  │  Monte Carlo logic)    │
          │  MLflow + SHAP         │  │                        │
          └───────────┬───────────┘  └──────────┬─────────────┘
                       │                          │
                       └──────────┬───────────────┘
                                  ▼
                        ┌─────────────────────────┐
                        │     FastAPI Backend      │
                        │  /forecast /risk         │
                        │  /scenario /fraud         │
                        │  /dashboard /exec-summary │
                        └────────────┬─────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │   Streamlit Dashboard     │
                        │  Executive multi-page app │
                        └─────────────────────────┘
```

**Design principle governing every arrow above:** the dashboard never talks to the database directly, and the scenario engine never trains its own models — everything routes through the API, and the API routes through one shared model/warehouse layer. This is what makes it read as a *platform* instead of five scripts glued together, and it's also just correct engineering practice (single source of truth, no duplicated logic between the API and the dashboard).

---

## 3. Data Warehouse Design

### Star Schema

**Fact table**

`fact_claims` — one row per claim line. Grain: claim_line_id.
Key measures: `billed_amount`, `allowed_amount`, `paid_amount`, `member_responsibility`, `days_to_adjudicate`.
Foreign keys to every dimension below plus `claim_type` (medical / pharmacy) and `claim_status`.

**Dimension tables**

| Dimension | Purpose | SCD? |
|---|---|---|
| `dim_member` | Demographics, enrollment, plan, risk tier | **Type 2** — plan and risk-tier changes tracked over time |
| `dim_provider` | Specialty, network status, tier | Type 1 (simple overwrite) |
| `dim_pharmacy` | Chain, retail vs. mail, network status | Type 1 |
| `dim_diagnosis` | ICD-10 code, category, chronic flag | Type 1 (reference data, rarely changes) |
| `dim_procedure` | CPT code, category | Type 1 |
| `dim_drug` | NDC code, therapeutic class, formulary tier | **Type 2** — formulary tier changes are a real, recurring PBM business event |
| `dim_calendar` | Standard date dimension, fiscal periods | N/A (static) |
| `dim_plan` | Plan design: deductible, OOP max, premium | Type 1 |
| `dim_geography` | State, region, ZIP3 | Type 1 |

**Why only two SCD Type 2 dimensions, not all nine:** every dimension *could* be SCD2 in a real enterprise system, but implementing all nine would be checkbox engineering with no differentiated learning value. `dim_member` and `dim_drug` are chosen because they're the two dimensions where **history actually changes the answer to a real business question** — "what was this member's risk tier when this claim was incurred" and "was this drug on formulary at time of fill" are questions a real PBM analyst asks constantly. The README will state explicitly why these two and not the rest, which is itself a signal of engineering judgment rather than default over-application of a pattern.

---

## 4. Advanced SQL — tied to specific business questions, not shown for their own sake

| SQL Technique | Business Question It Answers |
|---|---|
| Window functions (`SUM() OVER`, `RANK() OVER`, `LAG()`) | "Rank members by trailing-12-month cost"; "month-over-month cost change per plan" |
| CTEs (multi-step) | "Build member risk profile: enrollment → claims → diagnoses → risk score inputs" in one readable query |
| Recursive CTE | "Roll up claims cost across a multi-facility provider health system" (provider → parent org hierarchy) — included once, for this one realistic case, not forced elsewhere |
| Materialized view | `mv_monthly_cost_by_plan_geography` — pre-aggregated for dashboard load performance; refreshed on ETL completion |
| View | `vw_member_risk_profile` — the single source both the risk model's feature pipeline and the dashboard query against, so they can never drift out of sync |
| Stored function | `fn_scd2_merge_member()` — encapsulates the Type 2 merge logic so the ETL script calls one function instead of hand-rolling merge SQL in Python |
| Partitioning | `fact_claims` partitioned by claim date (monthly range partitions) — the realistic answer to "this table will have millions of rows and most queries filter by date" |
| Indexing | Composite indexes on `(member_id, date_id)` and `(provider_id, date_id)` — the two join patterns 90% of analytical queries will use |

Every technique above is justified in the table itself — that justification becomes a section of the README, so a reviewer sees engineering judgment, not a checklist.

---

## 5. Data Engineering (ETL)

- **Staging → validation → load** pattern, not direct-to-warehouse writes.
- **Validation:** schema conformance, referential integrity (does this claim's member_id exist in dim_member?), business-rule checks (`paid_amount <= billed_amount`).
- **Duplicate detection:** composite-key matching (member + provider + service_date + procedure) — the same pattern you've already built and validated in production data-quality work, applied here to a new domain.
- **Incremental loading:** watermark-based (`last_loaded_timestamp`), `INSERT ... ON CONFLICT` upserts into facts, stored-function-driven SCD2 merges into `dim_member` and `dim_drug`.
- **Error handling:** failed records go to a `quarantine` table with a reason code, not silently dropped — the pipeline reports " loaded, 12 quarantined" rather than failing opaquely or lying about completeness.
- **Logging:** structured (JSON) logs per pipeline run — row counts in/out, validation failures, duration — the minimum a real data engineering team would require before trusting a pipeline.

---

## 6. Decision Science Components

| Component | Method | Why This Method |
|---|---|---|
| **Cost forecasting** | Prophet + LightGBM ensemble | Directly reuses your validated petrochemical forecasting methodology — same ensemble pattern, same honest metric reporting, new domain |
| **Risk scoring** | XGBoost/LightGBM classifier, SHAP explainability | Reuses your fraud/loan-default ensemble + explainability pattern |
| **Readmission prediction** | Binary classification (XGBoost), threshold-tuned | Standard, well-understood healthcare ML problem — clean, defensible, expected by this audience |
| **Fraud detection** | Isolation Forest + supervised ensemble (your established pattern) | Direct reuse of your validated Behavioral Anomaly Detection approach |
| **Trend analysis** | SQL window functions + materialized views (not ML) | Deliberately *not* a model — some questions are answered better by SQL than by ML, and showing you know the difference is itself a signal |
| **Scenario simulation** | Deterministic elasticity model + Monte Carlo (numpy) for uncertainty bands | Full Bayesian MCMC (as in the MMM project) would be too slow for live Streamlit slider interaction — this is a deliberate, explainable trade-off between the MMM project's rigor and this project's need for real-time responsiveness. That trade-off itself belongs in the README as an engineering decision. |

---

## 7. The Scenario Engine (the platform's centerpiece)

A single Python module (`scenario_engine.py`), called identically by the API and (indirectly, via the API) the dashboard:

**Inputs:** claim volume Δ%, drug price Δ%, reimbursement rate Δ%, fraud rate Δ%
**Process:** applies deltas to the current baseline (pulled from the warehouse), propagates through the cost forecast model and risk model, computes financial impact (Δ total cost, loss ratio effect) and risk impact (shift in risk-tier distribution)
**Output:** financial impact, risk impact, updated forecast, and a plain-language recommendation string (rule-based, not LLM-generated — keeps this component deterministic, testable, and fast; LLM narrative generation is a documented "future work" item, not a core dependency)

---

## 8. API Layer (FastAPI)

| Endpoint | Returns |
|---|---|
| `GET /forecast` | Cost/volume forecast with confidence interval |
| `GET /risk/{member_id}` | Member risk score + SHAP top drivers |
| `POST /scenario` | Financial/risk impact for given scenario parameters |
| `GET /fraud` | Flagged claims above threshold, with explainability |
| `GET /dashboard` | Pre-aggregated KPI payload for the dashboard |
| `GET /executive-summary` | Rule-based narrative summary of current state |

FastAPI's auto-generated OpenAPI/Swagger docs serve as the API documentation deliverable — no separate hand-written API doc needed, just linked prominently in the README.

---

## 9. Dashboard (Streamlit, multi-page)

1. **Executive Overview** — KPIs, trend charts, loss ratio
2. **Risk & Forecast** — cost forecast with confidence bands, risk-tier distribution
3. **Scenario Analysis** — interactive sliders → live recalculated financial/risk impact, waterfall chart
4. **Fraud & Claims Quality** — flagged claims table, SHAP explanations
5. **Executive Summary** — narrative + recommendations

---

## 10. Documentation Plan

- Architecture diagram (the one above, cleaned up — Mermaid renders natively in GitHub READMEs)
- Business problem statement (Section 1 above, expanded)
- Star schema ERD
- SQL design rationale (Section 4's table, expanded into prose)
- Engineering decisions log — ADR-style short entries: *why PostgreSQL not Spark* (dataset scale doesn't need distributed compute — using Spark here would be over-engineering, and saying so is a better signal than using it anyway), *why synthetic data* (Section 0), *why deterministic scenario engine not Bayesian* (Section 6)
- Model evaluation tables (metrics per model, same honest-reporting style as your existing projects)
- Deployment guide (Docker Compose: Postgres + API + dashboard, one command)
- Screenshots of all 5 dashboard pages
- Link to live Swagger docs

---

## 11. Development Roadmap

| Phase | Deliverable |
|---|---|
| **0** | This document, approved |
| **1 — Data Foundation** | Star schema DDL, synthetic data generator with documented ground truth, initial full load |
| **2 — SQL Layer** | Views, materialized views, stored functions, partitioning, indexing, recursive CTE |
| **3 — Decision Science** | Risk, readmission, fraud, forecast models — trained, MLflow-tracked, SHAP-explained, threshold-tuned |
| **4 — Scenario Engine** | `scenario_engine.py` built on Phase 3 models |
| **5 — API** | FastAPI wrapping Phases 3–4 |
| **6 — Dashboard** | Streamlit multi-page app consuming Phase 5 |
| **7 — Documentation & Deployment** | README, diagrams, screenshots, Docker Compose, optional cloud deploy |

This is realistically a multi-week build, not a weekend one — flagging that now so scope expectations are set before Phase 1 starts.

---

## 12. Risks & Assumptions

| Risk / Assumption | Mitigation |
|---|---|
| No real claims data exists to use | Synthetic data with documented, injected ground truth (Section 0) — disclosed prominently, not a footnote |
| Scope creep given the length of the original requirements list | Strict phase gating; nothing gets built without a stated business question it answers (Section 4's pattern applied throughout) |
| "Production-quality" could be oversold for a solo project | README will scope the claim honestly: *demonstrates production engineering patterns at appropriate solo-project scale* — not literal Fortune 500 infrastructure (no Kubernetes cluster, no real load, no on-call history) |
| Business logic (loss ratio, PMPM, formulary tiers) needs to be realistic without real industry experience | These are well-documented, publicly known PBM/insurance concepts — achievable accurately without insider knowledge, but will be double-checked against public sources before implementation |
| Interview question: "Is this real claims data?" | Answer is always, immediately: "No — synthetic by design, for the same reason any of us would refuse to touch real PHI without authorization. Here's how I validated it against known ground truth instead." This is a stronger answer than dodging the question, and it should be rehearsed before this project goes on a resume. |

---

## 13. Seniority-Level Estimate

**This reads as strong Senior IC portfolio evidence — not Staff, and I want to be precise about why.**

Any single component here — a star schema, an XGBoost model, a FastAPI service, a Streamlit dashboard — is within reach of a solid Mid-level engineer. What pushes the *whole* toward Senior is:
- Integrating data engineering, decision science, and product-facing tooling into one coherent system with a single source of truth (Section 2's design principle)
- Making and justifying real engineering trade-offs (Spark vs. Postgres, Bayesian vs. deterministic simulation, which dimensions get SCD2 and which don't) instead of defaulting to the most complex option everywhere
- Documentation and validation discipline consistent with your existing portfolio pattern (disclosing synthetic data, validating against ground truth, reporting honest metrics)

**Why not Staff:** Staff-level evidence typically requires organizational influence, real production operational maturity (on-call, incident history, real user load, cross-team system design at scale), and mentorship — none of which a solo portfolio project can demonstrate, regardless of technical scope. Claiming Staff-level from this would be exactly the kind of overreach a Bar Raiser catches in the first ten minutes. Frame it as Senior in interviews; let the interviewer decide if the depth reads as more.

---

## Next Step

This document is the Phase 0 deliverable. Nothing gets built until you sign off on:
1. Option A (self-generated synthetic data) vs. Option B (CMS DE-SynPUF) — Section 0
2. The two-SCD2-dimension scope — Section 3
3. The 7-phase roadmap — Section 11

Once approved, Phase 1 starts with the schema DDL and the synthetic data generator.
