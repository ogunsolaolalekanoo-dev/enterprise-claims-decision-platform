-- =====================================================================
-- SCD Type 2 merge functions.
-- Called by the ETL pipeline instead of hand-rolling merge logic in
-- Python — keeps the merge semantics in one tested, reusable place.
-- =====================================================================

-- ---------------------------------------------------------------------
-- fn_scd2_merge_member
-- Given a new snapshot of a member's attributes, closes out the current
-- row if anything tracked has changed, and inserts a new current row.
-- No-ops if nothing changed (idempotent — safe to call every ETL run
-- for every member without creating spurious history).
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_scd2_merge_member(
    p_member_id     VARCHAR,
    p_birth_year    SMALLINT,
    p_gender        CHAR(1),
    p_enrollment_date DATE,
    p_plan_id       INT,
    p_geography_id  INT,
    p_risk_tier     VARCHAR,
    p_effective_date DATE
) RETURNS VOID AS $$
DECLARE
    v_current RECORD;
BEGIN
    SELECT * INTO v_current
    FROM dim_member
    WHERE member_id = p_member_id AND is_current
    LIMIT 1;

    -- New member entirely: insert first row, nothing to close.
    IF NOT FOUND THEN
        INSERT INTO dim_member (member_id, birth_year, gender, enrollment_date,
                                 plan_id, geography_id, risk_tier,
                                 valid_from, valid_to, is_current)
        VALUES (p_member_id, p_birth_year, p_gender, p_enrollment_date,
                p_plan_id, p_geography_id, p_risk_tier,
                p_effective_date, NULL, TRUE);
        RETURN;
    END IF;

    -- Existing member, nothing tracked has changed: no-op.
    IF v_current.plan_id = p_plan_id AND v_current.risk_tier = p_risk_tier
       AND v_current.geography_id = p_geography_id THEN
        RETURN;
    END IF;

    -- Existing member, a tracked attribute changed: close old row, open new one.
    UPDATE dim_member
       SET valid_to = p_effective_date - INTERVAL '1 day', is_current = FALSE
     WHERE member_sk = v_current.member_sk;

    INSERT INTO dim_member (member_id, birth_year, gender, enrollment_date,
                             plan_id, geography_id, risk_tier,
                             valid_from, valid_to, is_current)
    VALUES (p_member_id, p_birth_year, p_gender, p_enrollment_date,
            p_plan_id, p_geography_id, p_risk_tier,
            p_effective_date, NULL, TRUE);
END;
$$ LANGUAGE plpgsql;

-- ---------------------------------------------------------------------
-- fn_scd2_merge_drug
-- Same pattern, for formulary tier changes on dim_drug.
-- ---------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fn_scd2_merge_drug(
    p_ndc_code          VARCHAR,
    p_drug_name         VARCHAR,
    p_therapeutic_class VARCHAR,
    p_brand_or_generic  VARCHAR,
    p_formulary_tier    SMALLINT,
    p_effective_date    DATE
) RETURNS VOID AS $$
DECLARE
    v_current RECORD;
BEGIN
    SELECT * INTO v_current
    FROM dim_drug
    WHERE ndc_code = p_ndc_code AND is_current
    LIMIT 1;

    IF NOT FOUND THEN
        INSERT INTO dim_drug (ndc_code, drug_name, therapeutic_class, brand_or_generic,
                               formulary_tier, valid_from, valid_to, is_current)
        VALUES (p_ndc_code, p_drug_name, p_therapeutic_class, p_brand_or_generic,
                p_formulary_tier, p_effective_date, NULL, TRUE);
        RETURN;
    END IF;

    IF v_current.formulary_tier = p_formulary_tier THEN
        RETURN;
    END IF;

    UPDATE dim_drug
       SET valid_to = p_effective_date - INTERVAL '1 day', is_current = FALSE
     WHERE drug_sk = v_current.drug_sk;

    INSERT INTO dim_drug (ndc_code, drug_name, therapeutic_class, brand_or_generic,
                           formulary_tier, valid_from, valid_to, is_current)
    VALUES (p_ndc_code, p_drug_name, p_therapeutic_class, p_brand_or_generic,
            p_formulary_tier, p_effective_date, NULL, TRUE);
END;
$$ LANGUAGE plpgsql;
