-- =====================================================================
-- Views, materialized view, and analytical SQL examples.
-- Every object here is tied to a specific business question — see
-- comment above each one.
-- =====================================================================

-- ---------------------------------------------------------------------
-- vw_member_risk_profile
-- Business question: "What does this member's risk picture look like
-- right now?" — single source of truth used by BOTH the risk model's
-- feature pipeline (Phase 3) and the dashboard, so they can never
-- silently drift out of sync with each other.
-- ---------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_member_risk_profile AS
SELECT
    m.member_id,
    m.risk_tier,
    m.plan_id,
    COUNT(DISTINCT f.claim_id)                         AS claim_count_ltm,
    COALESCE(SUM(f.paid_amount), 0)                    AS total_paid_ltm,
    COALESCE(SUM(f.paid_amount) FILTER (
        WHERE d.is_chronic), 0)                         AS chronic_related_paid_ltm,
    COUNT(DISTINCT d.diagnosis_id) FILTER (
        WHERE d.is_chronic)                             AS distinct_chronic_conditions
FROM dim_member m
LEFT JOIN fact_claims f
       ON f.member_sk = m.member_sk
      AND f.service_date >= (CURRENT_DATE - INTERVAL '12 months')
LEFT JOIN dim_diagnosis d ON d.diagnosis_id = f.diagnosis_id
WHERE m.is_current
GROUP BY m.member_id, m.risk_tier, m.plan_id;

-- ---------------------------------------------------------------------
-- mv_monthly_cost_by_plan_geography
-- Business question: "What's the cost trend by plan and region?" —
-- this is a dashboard-page-one query. Pre-aggregated as a materialized
-- view because computing it live over millions of claim rows on every
-- dashboard page load is the wrong trade-off; refreshed at the end of
-- every ETL run instead.
-- ---------------------------------------------------------------------
CREATE MATERIALIZED VIEW mv_monthly_cost_by_plan_geography AS
SELECT
    c.year,
    c.month,
    p.plan_name,
    g.region,
    COUNT(DISTINCT f.claim_id)      AS claim_count,
    SUM(f.paid_amount)              AS total_paid,
    SUM(f.paid_amount) / NULLIF(COUNT(DISTINCT f.member_sk), 0) AS paid_per_member
FROM fact_claims f
JOIN dim_calendar c   ON c.date_id = f.date_id
JOIN dim_plan p       ON p.plan_id = f.plan_id
JOIN dim_geography g  ON g.geography_id = f.geography_id
GROUP BY c.year, c.month, p.plan_name, g.region;

CREATE UNIQUE INDEX idx_mv_monthly_cost_pk
    ON mv_monthly_cost_by_plan_geography(year, month, plan_name, region);

-- Called at the end of every ETL run (see etl/load_data.py):
--   REFRESH MATERIALIZED VIEW CONCURRENTLY mv_monthly_cost_by_plan_geography;

-- ---------------------------------------------------------------------
-- Recursive CTE: provider health-system rollup.
-- Business question: "This facility is part of a larger health system —
-- what's our total cost exposure across the whole parent organization,
-- not just this one location?" Included once, for this one realistic
-- case — not used elsewhere in the schema as decoration.
-- ---------------------------------------------------------------------
WITH RECURSIVE provider_hierarchy AS (
    -- Anchor: top-level organizations (no parent)
    SELECT provider_sk, provider_id, provider_name, parent_org_id, 1 AS level,
           provider_sk AS root_org_sk
    FROM dim_provider
    WHERE parent_org_id IS NULL

    UNION ALL

    -- Recursive step: walk down to child facilities
    SELECT dp.provider_sk, dp.provider_id, dp.provider_name, dp.parent_org_id,
           ph.level + 1, ph.root_org_sk
    FROM dim_provider dp
    JOIN provider_hierarchy ph ON dp.parent_org_id = ph.provider_sk
)
SELECT
    ph.root_org_sk,
    root.provider_name AS root_org_name,
    SUM(f.paid_amount)  AS total_system_cost
FROM provider_hierarchy ph
JOIN dim_provider root ON root.provider_sk = ph.root_org_sk
JOIN fact_claims f      ON f.provider_sk = ph.provider_sk
GROUP BY ph.root_org_sk, root.provider_name
ORDER BY total_system_cost DESC;

-- ---------------------------------------------------------------------
-- Window functions: member cost ranking + month-over-month plan trend.
-- Business questions: "Who are our highest-cost members this year?"
-- and "How is cost moving month over month for each plan?"
-- ---------------------------------------------------------------------

-- Rank members by trailing-12-month paid amount, within their plan.
SELECT
    m.member_id,
    p.plan_name,
    SUM(f.paid_amount) AS total_paid_ltm,
    RANK() OVER (PARTITION BY p.plan_id ORDER BY SUM(f.paid_amount) DESC) AS cost_rank_in_plan
FROM fact_claims f
JOIN dim_member m ON m.member_sk = f.member_sk
JOIN dim_plan p   ON p.plan_id = f.plan_id
WHERE f.service_date >= (CURRENT_DATE - INTERVAL '12 months')
GROUP BY m.member_id, p.plan_name, p.plan_id;

-- Month-over-month cost change per plan, using LAG().
SELECT
    plan_name, year, month, total_paid,
    total_paid - LAG(total_paid) OVER (
        PARTITION BY plan_name ORDER BY year, month
    ) AS mom_change,
    ROUND(
        100.0 * (total_paid - LAG(total_paid) OVER (PARTITION BY plan_name ORDER BY year, month))
        / NULLIF(LAG(total_paid) OVER (PARTITION BY plan_name ORDER BY year, month), 0), 1
    ) AS mom_pct_change
FROM mv_monthly_cost_by_plan_geography
ORDER BY plan_name, year, month;
