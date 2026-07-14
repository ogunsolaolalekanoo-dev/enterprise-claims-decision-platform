# Enterprise Claims Decision Support Platform (ECDSP)

**Status: Phase 1 of 7 complete** — data foundation (schema, synthetic data generator, ETL loader).
See `ARCHITECTURE.md` for the full design document and remaining phases.

> **All data in this project is synthetic.** No real member, provider, or
> claims data is used or represented anywhere. See `ARCHITECTURE.md` Section 0
> for why, and `etl/generate_synthetic_data.py` for how the synthetic data's
> ground truth is documented and injected.

---

## What's built (Phase 1)

- **`sql/01_schema.sql`** — full star schema: 9 dimension tables, 1 fact table
  (`fact_claims`, partitioned monthly by `service_date`), SCD Type 2 on
  `dim_member` and `dim_drug`, a quarantine table, and an ETL run-log table.
- **`sql/02_scd2_functions.sql`** — stored functions (`fn_scd2_merge_member`,
  `fn_scd2_merge_drug`) encapsulating Type 2 merge logic — idempotent, safe
  to call every ETL run.
- **`sql/03_views.sql`** — `vw_member_risk_profile` (shared by the model and
  the dashboard), `mv_monthly_cost_by_plan_geography` (materialized, refreshed
  per ETL run), a recursive CTE for provider health-system rollups, and
  window-function examples (member cost ranking, month-over-month trend).
- **`etl/generate_synthetic_data.py`** — generates all 10 tables with
  **documented, injected ground truth**:
  - Fraud rate: 1.5% of claims, injected as abnormally high billed amounts
    relative to peers (validated: fraud claims average $4,062 vs. $789 for
    legitimate ones — a clear, learnable signal for the Phase 3 fraud model)
  - Readmission rate: 12% target (used in Phase 3)
  - Annual cost trend: 6% YoY, injected via a time-based drift multiplier
    (used to validate the Phase 3 forecasting model)
  - Every run writes `ground_truth_manifest.json` alongside the data —
    this is what Phase 3's model evaluation checks its results against.
- **`etl/load_data.py`** — stage → validate → dedupe → load → quarantine →
  log pipeline. Composite-key duplicate detection, named validation failure
  reasons, nothing silently dropped. Supports `--dry-run` for testing without
  a database connection.

## How to run it

```bash
pip install -r requirements.txt

# 1. Generate synthetic data (small = fast dev cycle, full = final build)
cd etl
python generate_synthetic_data.py --scale small --out ../data

# 2. Validate the ETL logic without a database
python load_data.py --data-dir ../data --dry-run

# 3. Full load (requires PostgreSQL running — see Phase 7 for Docker Compose)
export ECDSP_DB_HOST=localhost
export ECDSP_DB_NAME=ecdsp
export ECDSP_DB_USER=ecdsp_user
export ECDSP_DB_PASSWORD=your_password
psql -h $ECDSP_DB_HOST -U $ECDSP_DB_USER -d $ECDSP_DB_NAME -f ../sql/01_schema.sql
psql -h $ECDSP_DB_HOST -U $ECDSP_DB_USER -d $ECDSP_DB_NAME -f ../sql/02_scd2_functions.sql
psql -h $ECDSP_DB_HOST -U $ECDSP_DB_USER -d $ECDSP_DB_NAME -f ../sql/03_views.sql
python load_data.py --data-dir ../data
```

## Verified so far (no live Postgres in this dev environment yet)

- Generator produces all 10 tables at both `small` and `full` scale with
  correct row counts and referential consistency.
- Injected fraud rate matches target exactly (0.015 target = 0.015 actual
  at small scale).
- Fraud signal is real and separable: mean billed amount $4,062 (fraud) vs.
  $789 (legitimate) — confirms the ground truth is learnable, not just present.
- ETL dry-run correctly reads, dedupes (caught 1 real duplicate via
  composite-key logic), and validates 15,000 synthetic claim rows.

**Not yet verified:** the SQL layer (schema, SCD2 functions, views) has not
been run against a live PostgreSQL instance — that requires either a local
Postgres install or the Docker Compose setup planned for Phase 7. Next
session should either stand up Postgres locally to validate Phases 1–2
end-to-end, or continue to Phase 3 (models) using the CSV output directly
and defer full DB validation to the Phase 7 Docker Compose milestone.

## Next: Phase 2

Apply `02_scd2_functions.sql` and `03_views.sql` against a real Postgres
instance and confirm the recursive CTE, materialized view, and SCD2 merge
functions behave as designed against the generated data.
