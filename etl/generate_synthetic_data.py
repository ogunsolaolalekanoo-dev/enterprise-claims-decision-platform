"""
Synthetic data generator for the Enterprise Claims Decision Support Platform.

CRITICAL: every row this script produces is synthetic. No real member,
provider, or claims data is used or represented anywhere in this project.

This generator's defining feature is that it INJECTS KNOWN GROUND TRUTH
into the data it produces, so every downstream model (fraud, readmission,
forecast) can be validated against a true answer instead of just an
internally-consistent metric. This is the same validation pattern used in
the Incrementality & Marketing Mix Measurement Engine project.

Ground truth injected here, and documented so it can be checked later:
  - FRAUD_RATE: target fraction of claims flagged as true fraud
  - READMISSION_RATE: target fraction of inpatient stays with a true
    30-day readmission
  - ANNUAL_COST_TREND: target year-over-year cost growth rate

Run:
    python generate_synthetic_data.py --scale small   # ~500 members, fast, for dev
    python generate_synthetic_data.py --scale full     # ~5,000 members, full build
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(42)
random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------
# Documented ground truth — these are the numbers every model in
# Phase 3 will be validated against. Do not change without updating
# the corresponding model-evaluation section of the README.
# ---------------------------------------------------------------------
GROUND_TRUTH = {
    "fraud_rate": 0.015,          # 1.5% of claims are true fraud
    "readmission_rate": 0.12,     # 12% of inpatient stays truly readmit within 30 days
    "annual_cost_trend": 0.06,    # 6% year-over-year cost growth, injected via drift
}

SCALE_CONFIG = {
    "small": {"n_members": 500, "n_providers": 40, "n_drugs": 80, "n_claims": 15_000},
    "full":  {"n_members": 5_000, "n_providers": 200, "n_drugs": 300, "n_claims": 200_000},
}

START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 12, 31)

REGIONS = {
    "Northeast": ["NY", "MA", "PA", "NJ"],
    "Midwest": ["IL", "OH", "MI", "WI"],
    "South": ["TX", "FL", "GA", "NC"],
    "West": ["CA", "WA", "AZ", "CO"],
}

THERAPEUTIC_CLASSES = [
    "Cardiovascular", "Diabetes", "Respiratory", "Oncology", "Mental Health",
    "Pain Management", "Antibiotics", "Dermatology", "Gastrointestinal",
]

DX_CATEGORIES = [
    ("Cardiovascular Disease", True), ("Type 2 Diabetes", True),
    ("Chronic Kidney Disease", True), ("COPD", True),
    ("Acute Respiratory Infection", False), ("Fracture", False),
    ("Laceration", False), ("Routine Checkup", False),
    ("Hypertension", True), ("Depression", True),
]

CPT_CATEGORIES = ["Office Visit", "Lab Test", "Imaging", "Surgery", "Inpatient Stay", "Emergency Visit"]


def gen_dim_calendar() -> pd.DataFrame:
    rows = []
    d = START_DATE
    while d <= END_DATE:
        rows.append({
            "date_id": int(d.strftime("%Y%m%d")),
            "full_date": d,
            "year": d.year,
            "quarter": (d.month - 1) // 3 + 1,
            "month": d.month,
            "month_name": d.strftime("%B"),
            "week_of_year": d.isocalendar()[1],
            "day_of_week": d.isoweekday(),
            "day_name": d.strftime("%A"),
            "is_weekend": d.isoweekday() >= 6,
            "is_holiday": False,
            "fiscal_year": d.year,
            "fiscal_period": d.month,
        })
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def gen_dim_geography() -> pd.DataFrame:
    rows, gid = [], 1
    for region, states in REGIONS.items():
        for state in states:
            for _ in range(2):
                rows.append({
                    "geography_id": gid, "state_code": state,
                    "state_name": fake.state(), "region": region,
                    "zip3": f"{random.randint(100, 999)}",
                    "msa_name": fake.city() + " MSA",
                })
                gid += 1
    return pd.DataFrame(rows)


def gen_dim_plan() -> pd.DataFrame:
    plans = [
        ("PPO-STD", "Standard PPO", "PPO", 1500, 6000, 450),
        ("PPO-PRM", "Premium PPO", "PPO", 500, 3000, 650),
        ("HDHP-01", "High Deductible", "HDHP", 3500, 7000, 280),
        ("HMO-STD", "Standard HMO", "HMO", 1000, 5000, 380),
        ("EPO-STD", "Standard EPO", "EPO", 1200, 5500, 400),
    ]
    return pd.DataFrame([
        {"plan_id": i + 1, "plan_code": c, "plan_name": n, "plan_type": t,
         "deductible": d, "oop_max": o, "premium_pmpm": p, "effective_year": 2024}
        for i, (c, n, t, d, o, p) in enumerate(plans)
    ])


def gen_dim_provider(n: int) -> pd.DataFrame:
    n_systems = max(3, n // 15)
    rows = []
    system_sks = list(range(1, n_systems + 1))
    for sk in system_sks:
        rows.append({
            "provider_sk": sk, "provider_id": f"SYS{sk:04d}",
            "provider_name": fake.company() + " Health System",
            "specialty": "Health System (Parent)", "network_status": "In-Network",
            "tier": 1, "parent_org_id": None,
        })
    next_sk = n_systems + 1
    while next_sk <= n:
        parent = random.choice(system_sks)
        rows.append({
            "provider_sk": next_sk, "provider_id": f"PRV{next_sk:05d}",
            "provider_name": fake.last_name() + " Medical Group",
            "specialty": random.choice(["Primary Care", "Cardiology", "Orthopedics", "Oncology", "Behavioral Health"]),
            "network_status": random.choices(["In-Network", "Out-of-Network"], weights=[0.85, 0.15])[0],
            "tier": random.choices([1, 2, 3], weights=[0.5, 0.35, 0.15])[0],
            "parent_org_id": parent,
        })
        next_sk += 1
    return pd.DataFrame(rows)


def gen_dim_pharmacy(n: int = 40) -> pd.DataFrame:
    chains = ["CareWell Pharmacy", "MedFirst Rx", "Community Drug", "MailRx Direct"]
    return pd.DataFrame([
        {"pharmacy_id": i + 1, "pharmacy_name": f"{random.choice(chains)} #{i+1}",
         "chain_name": random.choice(chains),
         "channel": random.choices(["Retail", "Mail"], weights=[0.8, 0.2])[0],
         "network_status": random.choices(["In-Network", "Out-of-Network"], weights=[0.9, 0.1])[0]}
        for i in range(n)
    ])


def gen_dim_diagnosis() -> pd.DataFrame:
    return pd.DataFrame([
        {"diagnosis_id": i + 1, "icd10_code": f"D{i+100}", "description": desc,
         "category": desc, "is_chronic": chronic}
        for i, (desc, chronic) in enumerate(DX_CATEGORIES)
    ])


def gen_dim_procedure() -> pd.DataFrame:
    return pd.DataFrame([
        {"procedure_id": i + 1, "cpt_code": f"{90000+i}", "description": cat, "category": cat}
        for i, cat in enumerate(CPT_CATEGORIES)
    ])


def gen_dim_drug(n: int) -> pd.DataFrame:
    rows, sk = [], 1
    for i in range(n):
        rows.append({
            "drug_sk": sk, "ndc_code": f"NDC{i:06d}",
            "drug_name": fake.word().capitalize() + random.choice(["ol", "pril", "statin", "mab", "azole"]),
            "therapeutic_class": random.choice(THERAPEUTIC_CLASSES),
            "brand_or_generic": random.choices(["Generic", "Brand"], weights=[0.75, 0.25])[0],
            "formulary_tier": random.choices([1, 2, 3, 4], weights=[0.4, 0.3, 0.2, 0.1])[0],
            "valid_from": START_DATE, "valid_to": None, "is_current": True,
        })
        sk += 1
    return pd.DataFrame(rows)


def gen_dim_member(n: int, plan_ids, geo_ids) -> pd.DataFrame:
    rows = []
    for i in range(n):
        risk = random.choices(
            ["Low", "Medium", "High", "Catastrophic"], weights=[0.55, 0.30, 0.12, 0.03]
        )[0]
        rows.append({
            "member_sk": i + 1, "member_id": f"MBR{i+1:06d}",
            "birth_year": random.randint(1945, 2010), "gender": random.choice(["M", "F"]),
            "enrollment_date": START_DATE, "plan_id": random.choice(plan_ids),
            "geography_id": random.choice(geo_ids), "risk_tier": risk,
            "valid_from": START_DATE, "valid_to": None, "is_current": True,
        })
    return pd.DataFrame(rows)


def gen_fact_claims(scale_cfg, members, providers, pharmacies, diagnoses, procedures, drugs, plans, geos, calendar):
    n_claims = scale_cfg["n_claims"]
    n_fraud = int(n_claims * GROUND_TRUTH["fraud_rate"])

    member_sks = members["member_sk"].tolist()
    provider_sks = providers["provider_sk"].tolist()
    pharmacy_ids = pharmacies["pharmacy_id"].tolist()
    diagnosis_ids = diagnoses["diagnosis_id"].tolist()
    procedure_ids = procedures["procedure_id"].tolist()
    drug_sks = drugs["drug_sk"].tolist()
    date_range = calendar["full_date"].tolist()

    inpatient_procedure_id = procedures.loc[procedures["category"] == "Inpatient Stay", "procedure_id"].iloc[0]

    # --- Persistent per-member cost propensity ---
    # Without this, member_sk would be selected uniformly at random for every
    # claim independently, giving each member's total cost across ANY time
    # window essentially zero correlation with their cost in any other window
    # (verified: this was the original design, and it produced a 0.0035
    # correlation between a member's 2024 and 2025 total cost -- no usable
    # signal for the Phase 3 risk scoring model at all). Real members have
    # persistent cost tendencies (chronic conditions, health status) that
    # correlate with risk_tier. This propensity is fixed once per member and
    # used both to weight how often they're selected for a claim AND to scale
    # the size of their claims, so the effect shows up consistently across
    # the whole 2-year window, not just within a single claim.
    risk_propensity_base = {"Low": 0.7, "Medium": 1.1, "High": 1.8, "Catastrophic": 3.0}
    member_propensity = {}
    for _, m in members.iterrows():
        base = risk_propensity_base.get(m["risk_tier"], 1.0)
        individual_noise = np.random.lognormal(mean=0, sigma=0.35)  # within-tier individual variation
        member_propensity[m["member_sk"]] = base * individual_noise

    propensity_weights = np.array([member_propensity[sk] for sk in member_sks])
    propensity_weights = propensity_weights / propensity_weights.sum()

    rows = []
    fraud_indices = set(random.sample(range(n_claims), n_fraud))
    next_claim_num = 0

    for i in range(n_claims):
        member_sk = np.random.choice(member_sks, p=propensity_weights)
        member_row = members.loc[members["member_sk"] == member_sk].iloc[0]
        service_date = random.choice(date_range)

        # Inject the annual cost trend: later dates skew toward higher billed amounts.
        years_elapsed = (service_date - START_DATE).days / 365.25
        trend_multiplier = (1 + GROUND_TRUTH["annual_cost_trend"]) ** years_elapsed

        is_fraud = i in fraud_indices
        claim_type = random.choices(["Medical", "Pharmacy"], weights=[0.7, 0.3])[0]
        procedure_id = random.choice(procedure_ids) if claim_type == "Medical" else None
        is_index_admission = claim_type == "Medical" and procedure_id == inpatient_procedure_id

        base_billed = np.random.lognormal(mean=6.0, sigma=1.1) * trend_multiplier * member_propensity[member_sk]
        if is_fraud:
            # True fraud pattern: abnormally high billed amount relative to peers —
            # this is the signal the fraud model in Phase 3 needs to learn to recover.
            base_billed *= random.uniform(3.0, 8.0)
        if is_index_admission:
            base_billed *= random.uniform(4.0, 10.0)  # inpatient stays cost meaningfully more

        allowed = round(base_billed * random.uniform(0.6, 0.95), 2)
        paid = round(allowed * random.uniform(0.7, 1.0), 2)
        member_resp = round(allowed - paid, 2)
        next_claim_num += 1

        row = {
            "claim_id": f"CLM{next_claim_num:07d}",
            "member_sk": member_sk,
            "provider_sk": random.choice(provider_sks) if claim_type == "Medical" else None,
            "pharmacy_id": random.choice(pharmacy_ids) if claim_type == "Pharmacy" else None,
            "diagnosis_id": random.choice(diagnosis_ids),
            "procedure_id": procedure_id,
            "drug_sk": random.choice(drug_sks) if claim_type == "Pharmacy" else None,
            "plan_id": int(member_row["plan_id"]),
            "geography_id": int(member_row["geography_id"]),
            "date_id": int(service_date.strftime("%Y%m%d")),
            "service_date": service_date,
            "claim_type": claim_type,
            "claim_status": random.choices(["Paid", "Denied", "Pending"], weights=[0.85, 0.1, 0.05])[0],
            "billed_amount": round(base_billed, 2),
            "allowed_amount": allowed,
            "paid_amount": paid,
            "member_responsibility": member_resp,
            "days_to_adjudicate": random.randint(1, 30),
            "is_fraud_truth": is_fraud,
            "is_index_admission": is_index_admission,
            "is_readmission_truth": False,  # set below, on a subset of index admissions
        }
        rows.append(row)

    claims_df = pd.DataFrame(rows)

    # --- Inject genuine readmissions, weighted by realistic risk factors ---
    # Real healthcare readmission rate is measured at the INDEX ADMISSION level:
    # of all inpatient stays, what fraction were followed by another inpatient
    # stay for the same member within 30 days? This is not decorative -- it is
    # the actual label the Phase 3 readmission model has to predict.
    #
    # Critically, the readmission flag is NOT assigned uniformly at random --
    # it's weighted by risk_tier and chronic-diagnosis status, the same way
    # real readmission risk correlates with patient acuity. A uniformly random
    # label would give the model nothing learnable (verified: this was the
    # first version, and it produced ~12% readmission rate across every risk
    # tier with no separation -- pure noise, not a usable target).
    index_admissions = claims_df[claims_df["is_index_admission"]].copy()
    member_risk = members.set_index("member_sk")["risk_tier"].to_dict()
    diag_chronic = diagnoses.set_index("diagnosis_id")["is_chronic"].to_dict()

    risk_weight = {"Low": 1.0, "Medium": 1.8, "High": 3.2, "Catastrophic": 5.0}
    weights = index_admissions.apply(
        lambda r: risk_weight.get(member_risk.get(r["member_sk"]), 1.0)
        * (2.2 if diag_chronic.get(r["diagnosis_id"], False) else 1.0),
        axis=1,
    ).values
    weights = weights / weights.sum()

    n_readmit = int(len(index_admissions) * GROUND_TRUTH["readmission_rate"])
    n_readmit = min(n_readmit, len(index_admissions))
    readmit_index_positions = np.random.choice(
        index_admissions.index, size=n_readmit, replace=False, p=weights
    )

    readmission_rows = []
    for pos in readmit_index_positions:
        claims_df.loc[pos, "is_readmission_truth"] = True
        idx_row = claims_df.loc[pos]
        readmit_date = idx_row["service_date"] + timedelta(days=random.randint(1, 30))
        readmit_billed = round(float(idx_row["billed_amount"]) * random.uniform(0.8, 1.2), 2)
        readmit_allowed = round(readmit_billed * random.uniform(0.6, 0.95), 2)
        readmit_paid = round(readmit_allowed * random.uniform(0.7, 1.0), 2)
        next_claim_num += 1
        readmission_rows.append({
            "claim_id": f"CLM{next_claim_num:07d}",
            "member_sk": idx_row["member_sk"],
            "provider_sk": idx_row["provider_sk"],
            "pharmacy_id": None,
            "diagnosis_id": idx_row["diagnosis_id"],
            "procedure_id": inpatient_procedure_id,
            "drug_sk": None,
            "plan_id": idx_row["plan_id"],
            "geography_id": idx_row["geography_id"],
            "date_id": int(readmit_date.strftime("%Y%m%d")) if readmit_date <= END_DATE else idx_row["date_id"],
            "service_date": readmit_date if readmit_date <= END_DATE else idx_row["service_date"],
            "claim_type": "Medical",
            "claim_status": "Paid",
            "billed_amount": readmit_billed,
            "allowed_amount": readmit_allowed,
            "paid_amount": readmit_paid,
            "member_responsibility": round(readmit_allowed - readmit_paid, 2),
            "days_to_adjudicate": random.randint(1, 30),
            "is_fraud_truth": False,
            "is_index_admission": False,  # this is the readmission EVENT, not a new index stay
            "is_readmission_truth": False,
        })

    if readmission_rows:
        readmit_df = pd.DataFrame(readmission_rows)
        for col in claims_df.columns:
            if col not in readmit_df.columns:
                readmit_df[col] = None
        readmit_df = readmit_df[claims_df.columns]  # match column order/set exactly
        claims_df = pd.concat([claims_df, readmit_df], ignore_index=True)

    return claims_df


def main(scale: str, out_dir: Path):
    cfg = SCALE_CONFIG[scale]
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating synthetic data at scale='{scale}' -> {cfg}")

    calendar = gen_dim_calendar()
    geography = gen_dim_geography()
    plans = gen_dim_plan()
    providers = gen_dim_provider(cfg["n_providers"])
    pharmacies = gen_dim_pharmacy()
    diagnoses = gen_dim_diagnosis()
    procedures = gen_dim_procedure()
    drugs = gen_dim_drug(cfg["n_drugs"])
    members = gen_dim_member(cfg["n_members"], plans["plan_id"].tolist(), geography["geography_id"].tolist())

    claims = gen_fact_claims(
        cfg, members, providers, pharmacies, diagnoses, procedures, drugs, plans, geography, calendar
    )

    tables = {
        "dim_calendar": calendar, "dim_geography": geography, "dim_plan": plans,
        "dim_provider": providers, "dim_pharmacy": pharmacies, "dim_diagnosis": diagnoses,
        "dim_procedure": procedures, "dim_drug": drugs, "dim_member": members,
        "fact_claims": claims,
    }
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"  wrote {path}  ({len(df):,} rows)")

    # Ground truth manifest — this is what Phase 3's model evaluation checks against.
    n_index = int(claims["is_index_admission"].sum())
    n_readmit = int(claims["is_readmission_truth"].sum())
    manifest = {
        "scale": scale,
        "ground_truth": GROUND_TRUTH,
        "actual_fraud_rate_in_data": round(claims["is_fraud_truth"].mean(), 4),
        "actual_readmission_rate_in_data": round(n_readmit / n_index, 4) if n_index else None,
        "n_index_admissions": n_index,
        "n_readmission_events": n_readmit,
        "row_counts": {k: len(v) for k, v in tables.items()},
    }
    with open(out_dir / "ground_truth_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"\nGround truth manifest written to {out_dir / 'ground_truth_manifest.json'}")
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=["small", "full"], default="small")
    parser.add_argument("--out", default="../data")
    args = parser.parse_args()
    main(args.scale, Path(__file__).parent / args.out)