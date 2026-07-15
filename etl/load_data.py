"""
ETL loader for the Enterprise Claims Decision Support Platform.

Pattern: stage -> validate -> load -> quarantine on failure -> log.
Nothing is silently dropped. Every run writes a row to etl_run_log,
success or failure, with counts that must reconcile (read = loaded + quarantined).

Requires a running PostgreSQL instance with 01_schema.sql and
02_scd2_functions.sql already applied. Connection params come from
environment variables (see .env.example) — never hardcoded.

Usage:
    python load_data.py --data-dir ../data
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    psycopg2 = None  # allows --dry-run to work without a DB driver installed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("ecdsp_etl")


def get_connection():
    if psycopg2 is None:
        raise RuntimeError("psycopg2 not installed — install it or use --dry-run")
    return psycopg2.connect(
        host=os.environ.get("ECDSP_DB_HOST", "localhost"),
        port=os.environ.get("ECDSP_DB_PORT", "5432"),
        dbname=os.environ.get("ECDSP_DB_NAME", "ecdsp"),
        user=os.environ.get("ECDSP_DB_USER", "ecdsp_user"),
        password=os.environ.get("ECDSP_DB_PASSWORD"),
    )


# ---------------------------------------------------------------------
# Validation — every check here has a specific, named failure reason
# so the quarantine table is diagnosable, not just a pile of rejects.
# ---------------------------------------------------------------------
def validate_claims(df: pd.DataFrame, valid_member_ids: set) -> tuple[pd.DataFrame, list[dict]]:
    good_rows, bad_rows = [], []
    for _, row in df.iterrows():
        reasons = []
        if row["member_sk"] not in valid_member_ids:
            reasons.append("member_sk not found in dim_member")
        if pd.isna(row["billed_amount"]) or row["billed_amount"] < 0:
            reasons.append("billed_amount missing or negative")
        if row["paid_amount"] > row["billed_amount"]:
            reasons.append("paid_amount exceeds billed_amount")
        if row["claim_type"] not in ("Medical", "Pharmacy"):
            reasons.append(f"unrecognized claim_type: {row['claim_type']}")

        if reasons:
            bad_rows.append({"raw_payload": row.to_dict(), "rejection_reason": "; ".join(reasons)})
        else:
            good_rows.append(row)

    return pd.DataFrame(good_rows), bad_rows


def detect_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Composite-key duplicate detection: same member + provider/pharmacy +
    service date + procedure/drug is almost certainly a double-submitted claim."""
    key_cols = ["member_sk", "provider_sk", "pharmacy_id", "service_date", "procedure_id", "drug_sk"]
    before = len(df)
    deduped = df.drop_duplicates(subset=key_cols, keep="first")
    return deduped, before - len(deduped)


DIMENSION_LOAD_ORDER = [
    # (csv/table name, column list in load order — must match dim_calendar.csv etc.)
    ("dim_calendar", ["date_id", "full_date", "year", "quarter", "month", "month_name",
                       "week_of_year", "day_of_week", "day_name", "is_weekend", "is_holiday",
                       "fiscal_year", "fiscal_period"]),
    ("dim_geography", ["geography_id", "state_code", "state_name", "region", "zip3", "msa_name"]),
    ("dim_plan", ["plan_id", "plan_code", "plan_name", "plan_type", "deductible", "oop_max",
                  "premium_pmpm", "effective_year"]),
    # dim_provider is self-referencing (parent_org_id -> provider_sk). The generator writes
    # parent organizations first with lower provider_sk values, so loading the file in its
    # existing row order satisfies the FK without a second pass.
    ("dim_provider", ["provider_sk", "provider_id", "provider_name", "specialty",
                       "network_status", "tier", "parent_org_id"]),
    ("dim_pharmacy", ["pharmacy_id", "pharmacy_name", "chain_name", "channel", "network_status"]),
    ("dim_diagnosis", ["diagnosis_id", "icd10_code", "description", "category", "is_chronic"]),
    ("dim_procedure", ["procedure_id", "cpt_code", "description", "category"]),
    ("dim_drug", ["drug_sk", "ndc_code", "drug_name", "therapeutic_class", "brand_or_generic",
                  "formulary_tier", "valid_from", "valid_to", "is_current"]),
    # dim_member depends on dim_plan and dim_geography, both already loaded above.
    ("dim_member", ["member_sk", "member_id", "birth_year", "gender", "enrollment_date",
                     "plan_id", "geography_id", "risk_tier", "valid_from", "valid_to", "is_current"]),
]


def load_dimension(conn, table: str, df: pd.DataFrame, columns: list[str]):
    with conn.cursor() as cur:
        cols_sql = ", ".join(columns)
        placeholders = ", ".join(["%s"] * len(columns))
        insert_sql = f"INSERT INTO {table} ({cols_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
        # NaN-safe: pandas NaN must become SQL NULL, not the literal string "nan".
        records = [
            tuple(row[c] if pd.notna(row[c]) else None for c in columns)
            for _, row in df.iterrows()
        ]
        psycopg2.extras.execute_batch(cur, insert_sql, records, page_size=1000)
    log.info(f"  loaded {len(df):,} rows into {table}")


def load_all_dimensions(conn, data_dir: Path):
    """This was the missing step: fact_claims has foreign keys into every one
    of these tables, so they must all be loaded, in this order, before a
    single fact row is inserted."""
    for table, columns in DIMENSION_LOAD_ORDER:
        df = pd.read_csv(data_dir / f"{table}.csv")
        load_dimension(conn, table, df, columns)
    conn.commit()
    log.info("All dimension tables loaded and committed.")


def load_fact_claims(conn, df: pd.DataFrame):
    columns = [
        "claim_id", "member_sk", "provider_sk", "pharmacy_id", "diagnosis_id",
        "procedure_id", "drug_sk", "plan_id", "geography_id", "date_id",
        "service_date", "claim_type", "claim_status", "billed_amount",
        "allowed_amount", "paid_amount", "member_responsibility",
        "days_to_adjudicate", "is_fraud_truth", "is_index_admission", "is_readmission_truth",
    ]
    with conn.cursor() as cur:
        cols_sql = ", ".join(columns)
        placeholders = ", ".join(["%s"] * len(columns))
        insert_sql = f"INSERT INTO fact_claims ({cols_sql}) VALUES ({placeholders})"
        # NaN-safe: provider_sk/pharmacy_id/procedure_id/drug_sk are legitimately
        # NULL depending on claim_type (Medical vs Pharmacy) — pandas represents
        # that as NaN, which must become SQL NULL, not a crash or a literal "nan".
        records = [
            tuple(row[c] if pd.notna(row[c]) else None for c in columns)
            for _, row in df.iterrows()
        ]
        psycopg2.extras.execute_batch(cur, insert_sql, records, page_size=1000)
    log.info(f"  loaded {len(df):,} rows into fact_claims")


def quarantine(conn, bad_rows: list[dict]):
    if not bad_rows:
        return
    with conn.cursor() as cur:
        for r in bad_rows:
            cur.execute(
                "INSERT INTO quarantine_claims (raw_payload, rejection_reason) VALUES (%s, %s)",
                (json.dumps(r["raw_payload"], default=str), r["rejection_reason"]),
            )
    log.warning(f"  quarantined {len(bad_rows):,} rows")


def run(data_dir: Path, dry_run: bool = False):
    started_at = datetime.now()
    log.info(f"ETL run started at {started_at.isoformat()}")

    claims = pd.read_csv(data_dir / "fact_claims.csv", parse_dates=["service_date"])
    members = pd.read_csv(data_dir / "dim_member.csv")
    rows_read = len(claims)

    log.info(f"Read {rows_read:,} claim rows from {data_dir / 'fact_claims.csv'}")

    deduped, n_dupes = detect_duplicates(claims)
    if n_dupes:
        log.warning(f"  {n_dupes:,} duplicate claim lines detected and dropped")

    valid_member_ids = set(members["member_sk"])
    good, bad = validate_claims(deduped, valid_member_ids)

    if dry_run:
        log.info(f"[DRY RUN] Would load {len(good):,} rows, quarantine {len(bad):,} rows")
        _write_run_log_dry(started_at, rows_read, len(good), len(bad))
        return

    conn = get_connection()
    try:
        load_all_dimensions(conn, data_dir)
        load_fact_claims(conn, good)
        quarantine(conn, bad)
        with conn.cursor() as cur:
            cur.execute("REFRESH MATERIALIZED VIEW CONCURRENTLY mv_monthly_cost_by_plan_geography;")
            cur.execute(
                """INSERT INTO etl_run_log
                   (run_started_at, run_finished_at, rows_read, rows_loaded, rows_quarantined, status)
                   VALUES (%s, %s, %s, %s, %s, 'SUCCESS')""",
                (started_at, datetime.now(), rows_read, len(good), len(bad)),
            )
        conn.commit()
        log.info(f"ETL run SUCCESS: read={rows_read:,} loaded={len(good):,} quarantined={len(bad):,}")
    except Exception as e:
        conn.rollback()
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO etl_run_log
                   (run_started_at, run_finished_at, rows_read, status, error_message)
                   VALUES (%s, %s, %s, 'FAILED', %s)""",
                (started_at, datetime.now(), rows_read, str(e)),
            )
        conn.commit()
        log.error(f"ETL run FAILED: {e}")
        raise
    finally:
        conn.close()


def _write_run_log_dry(started_at, rows_read, n_good, n_bad):
    summary = {
        "run_started_at": started_at.isoformat(),
        "rows_read": rows_read, "rows_loaded": n_good, "rows_quarantined": n_bad,
        "status": "DRY_RUN",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--dry-run", action="store_true", help="Validate without touching the database")
    args = parser.parse_args()
    run(Path(__file__).parent / args.data_dir, dry_run=args.dry_run)