-- =====================================================================
-- Enterprise Claims Decision Support Platform (ECDSP)
-- Phase 1: Star Schema DDL
-- All data loaded against this schema is SYNTHETIC. See README.md.
-- =====================================================================

-- ---------------------------------------------------------------------
-- DIMENSION: Calendar (static, generated once, no SCD)
-- ---------------------------------------------------------------------
CREATE TABLE dim_calendar (
    date_id         INT PRIMARY KEY,          -- YYYYMMDD
    full_date       DATE NOT NULL UNIQUE,
    year            SMALLINT NOT NULL,
    quarter         SMALLINT NOT NULL,
    month           SMALLINT NOT NULL,
    month_name      VARCHAR(20) NOT NULL,
    week_of_year    SMALLINT NOT NULL,
    day_of_week     SMALLINT NOT NULL,          -- 1=Monday .. 7=Sunday
    day_name        VARCHAR(20) NOT NULL,
    is_weekend      BOOLEAN NOT NULL,
    is_holiday      BOOLEAN NOT NULL DEFAULT FALSE,
    fiscal_year     SMALLINT NOT NULL,
    fiscal_period   SMALLINT NOT NULL
);

-- ---------------------------------------------------------------------
-- DIMENSION: Geography (Type 1 — overwrite on change)
-- ---------------------------------------------------------------------
CREATE TABLE dim_geography (
    geography_id    SERIAL PRIMARY KEY,
    state_code      CHAR(2) NOT NULL,
    state_name      VARCHAR(50) NOT NULL,
    region          VARCHAR(20) NOT NULL,        -- Northeast / Midwest / South / West
    zip3            CHAR(3) NOT NULL,
    msa_name        VARCHAR(100)
);

-- ---------------------------------------------------------------------
-- DIMENSION: Plan (Type 1)
-- ---------------------------------------------------------------------
CREATE TABLE dim_plan (
    plan_id         SERIAL PRIMARY KEY,
    plan_code       VARCHAR(20) NOT NULL UNIQUE,
    plan_name       VARCHAR(100) NOT NULL,
    plan_type       VARCHAR(30) NOT NULL,        -- HMO / PPO / HDHP / EPO
    deductible      NUMERIC(10,2) NOT NULL,
    oop_max         NUMERIC(10,2) NOT NULL,
    premium_pmpm    NUMERIC(10,2) NOT NULL,      -- per-member-per-month premium
    effective_year  SMALLINT NOT NULL
);

-- ---------------------------------------------------------------------
-- DIMENSION: Member — Type 2 SCD
-- Business question this history answers: "What was this member's plan
-- and risk tier at the time a given claim was incurred?"
-- ---------------------------------------------------------------------
CREATE TABLE dim_member (
    member_sk       BIGSERIAL PRIMARY KEY,       -- surrogate key
    member_id       VARCHAR(20) NOT NULL,        -- natural/business key
    birth_year      SMALLINT NOT NULL,           -- year only: no synthetic DOB precision needed
    gender          CHAR(1) NOT NULL,
    enrollment_date DATE NOT NULL,
    plan_id         INT NOT NULL REFERENCES dim_plan(plan_id),
    geography_id    INT NOT NULL REFERENCES dim_geography(geography_id),
    risk_tier       VARCHAR(20) NOT NULL,        -- Low / Medium / High / Catastrophic
    valid_from      DATE NOT NULL,
    valid_to        DATE,                        -- NULL = currently active row
    is_current      BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX idx_dim_member_natural_current ON dim_member(member_id) WHERE is_current;

-- ---------------------------------------------------------------------
-- DIMENSION: Provider (Type 1) — self-referencing for recursive CTE
-- (multi-facility health system rollups)
-- ---------------------------------------------------------------------
CREATE TABLE dim_provider (
    provider_sk     BIGSERIAL PRIMARY KEY,
    provider_id     VARCHAR(20) NOT NULL UNIQUE, -- synthetic NPI-style ID
    provider_name   VARCHAR(150) NOT NULL,
    specialty       VARCHAR(80) NOT NULL,
    network_status  VARCHAR(20) NOT NULL,        -- In-Network / Out-of-Network
    tier            SMALLINT NOT NULL,           -- 1 (preferred) .. 3
    parent_org_id   BIGINT REFERENCES dim_provider(provider_sk)  -- NULL = top of hierarchy
);

-- ---------------------------------------------------------------------
-- DIMENSION: Pharmacy (Type 1)
-- ---------------------------------------------------------------------
CREATE TABLE dim_pharmacy (
    pharmacy_id     SERIAL PRIMARY KEY,
    pharmacy_name   VARCHAR(150) NOT NULL,
    chain_name      VARCHAR(80),
    channel         VARCHAR(20) NOT NULL,        -- Retail / Mail
    network_status  VARCHAR(20) NOT NULL
);

-- ---------------------------------------------------------------------
-- DIMENSION: Diagnosis (Type 1 — reference data, rarely changes)
-- ---------------------------------------------------------------------
CREATE TABLE dim_diagnosis (
    diagnosis_id    SERIAL PRIMARY KEY,
    icd10_code      VARCHAR(10) NOT NULL UNIQUE,
    description     VARCHAR(200) NOT NULL,
    category        VARCHAR(80) NOT NULL,
    is_chronic      BOOLEAN NOT NULL DEFAULT FALSE
);

-- ---------------------------------------------------------------------
-- DIMENSION: Procedure (Type 1)
-- ---------------------------------------------------------------------
CREATE TABLE dim_procedure (
    procedure_id    SERIAL PRIMARY KEY,
    cpt_code        VARCHAR(10) NOT NULL UNIQUE,
    description     VARCHAR(200) NOT NULL,
    category        VARCHAR(80) NOT NULL
);

-- ---------------------------------------------------------------------
-- DIMENSION: Drug Reference — Type 2 SCD
-- Business question this history answers: "Was this drug on formulary,
-- and at what tier, at the time it was filled?"
-- ---------------------------------------------------------------------
CREATE TABLE dim_drug (
    drug_sk           BIGSERIAL PRIMARY KEY,
    ndc_code          VARCHAR(15) NOT NULL,      -- natural key
    drug_name         VARCHAR(150) NOT NULL,
    therapeutic_class VARCHAR(80) NOT NULL,
    brand_or_generic  VARCHAR(10) NOT NULL,
    formulary_tier    SMALLINT NOT NULL,          -- 1 (preferred generic) .. 4 (specialty)
    valid_from        DATE NOT NULL,
    valid_to          DATE,
    is_current        BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX idx_dim_drug_natural_current ON dim_drug(ndc_code) WHERE is_current;

-- ---------------------------------------------------------------------
-- FACT: Claims — grain = one row per claim line
-- Partitioned by service_date (monthly range partitions)
-- ---------------------------------------------------------------------
CREATE TABLE fact_claims (
    claim_line_id       BIGSERIAL,
    claim_id            VARCHAR(20) NOT NULL,     -- groups lines into one claim
    member_sk           BIGINT NOT NULL REFERENCES dim_member(member_sk),
    provider_sk         BIGINT REFERENCES dim_provider(provider_sk),
    pharmacy_id         INT REFERENCES dim_pharmacy(pharmacy_id),
    diagnosis_id        INT REFERENCES dim_diagnosis(diagnosis_id),
    procedure_id        INT REFERENCES dim_procedure(procedure_id),
    drug_sk             BIGINT REFERENCES dim_drug(drug_sk),
    plan_id             INT NOT NULL REFERENCES dim_plan(plan_id),
    geography_id        INT NOT NULL REFERENCES dim_geography(geography_id),
    date_id             INT NOT NULL REFERENCES dim_calendar(date_id),
    service_date        DATE NOT NULL,            -- duplicated for partition key
    claim_type          VARCHAR(20) NOT NULL,      -- Medical / Pharmacy
    claim_status        VARCHAR(20) NOT NULL,      -- Paid / Denied / Pending
    billed_amount       NUMERIC(12,2) NOT NULL,
    allowed_amount       NUMERIC(12,2) NOT NULL,
    paid_amount          NUMERIC(12,2) NOT NULL,
    member_responsibility NUMERIC(12,2) NOT NULL,
    days_to_adjudicate   SMALLINT,
    is_fraud_truth       BOOLEAN NOT NULL DEFAULT FALSE,  -- injected ground truth, synthetic data only
    is_index_admission   BOOLEAN NOT NULL DEFAULT FALSE,  -- TRUE if this is an inpatient stay (candidate for readmission analysis)
    is_readmission_truth BOOLEAN NOT NULL DEFAULT FALSE,  -- TRUE if this index admission was followed by a genuine 30-day readmission (injected ground truth)
    load_timestamp       TIMESTAMP NOT NULL DEFAULT now(),
    CONSTRAINT chk_paid_le_billed CHECK (paid_amount <= billed_amount),
    PRIMARY KEY (claim_line_id, service_date)
) PARTITION BY RANGE (service_date);

-- Two years of monthly partitions (2024-01 through 2025-12), plus a
-- catch-all default so late/out-of-range data never fails to load silently.
DO $$
DECLARE
    d DATE := DATE '2024-01-01';
BEGIN
    WHILE d < DATE '2026-01-01' LOOP
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS fact_claims_%s PARTITION OF fact_claims
             FOR VALUES FROM (%L) TO (%L);',
            to_char(d, 'YYYY_MM'), d, (d + INTERVAL '1 month')::date
        );
        d := d + INTERVAL '1 month';
    END LOOP;
END $$;

CREATE TABLE IF NOT EXISTS fact_claims_default PARTITION OF fact_claims DEFAULT;

-- The two join patterns that will dominate analytical query load:
CREATE INDEX idx_fact_claims_member_date ON fact_claims(member_sk, date_id);
CREATE INDEX idx_fact_claims_provider_date ON fact_claims(provider_sk, date_id);

-- ---------------------------------------------------------------------
-- QUARANTINE table — rejected records land here with a reason, never
-- silently dropped.
-- ---------------------------------------------------------------------
CREATE TABLE quarantine_claims (
    quarantine_id    BIGSERIAL PRIMARY KEY,
    raw_payload      JSONB NOT NULL,
    rejection_reason VARCHAR(200) NOT NULL,
    quarantined_at   TIMESTAMP NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- ETL run log — structured record of every pipeline execution.
-- ---------------------------------------------------------------------
CREATE TABLE etl_run_log (
    run_id            BIGSERIAL PRIMARY KEY,
    run_started_at    TIMESTAMP NOT NULL,
    run_finished_at   TIMESTAMP,
    rows_read         INT,
    rows_loaded       INT,
    rows_quarantined  INT,
    status            VARCHAR(20) NOT NULL,        -- RUNNING / SUCCESS / FAILED
    error_message     TEXT
);