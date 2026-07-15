"""
Phase 4: Scenario Engine.

The executive decision-support centerpiece: answers "what happens if claim
volume increases 15%?" / "what happens if drug prices increase?" /
"what happens if reimbursement changes?" / "what happens if fraud
increases?" with a financial impact, risk impact, and a rule-based
recommendation.

Design choice, documented per ARCHITECTURE.md Section 6: this uses a
deterministic elasticity model + Monte Carlo (numpy) for uncertainty bands,
NOT full Bayesian MCMC (as in the Incrementality/MMM project). That's a
deliberate trade-off -- Bayesian MCMC is too slow for live interactive use
(the Phase 6 Streamlit dashboard needs this to respond to a slider in
under a second, not run a multi-minute sampler), in exchange for less
rigorous uncertainty quantification than the MMM project's approach.

This module is called identically by the Phase 5 API and (via the API)
the Phase 6 dashboard -- there is exactly one place scenario math happens,
so the API and the dashboard can never silently drift out of sync with
each other.

Run standalone for a quick check:
    python scenario_engine.py --data-dir ../data --volume-pct 15 --drug-price-pct 5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_baseline(data_dir: Path, baseline_year: int = 2025) -> dict:
    """Pull the current-state numbers every scenario is measured against.
    This is real, historical data -- not a forecast -- so there is no
    uncertainty at this step; uncertainty enters later, in the elasticity
    assumptions applied on top of this baseline."""
    claims = pd.read_csv(data_dir / "fact_claims.csv", parse_dates=["service_date"])
    members = pd.read_csv(data_dir / "dim_member.csv")

    yr = claims[claims["service_date"].dt.year == baseline_year]
    by_risk_tier = (
        yr.merge(members[["member_sk", "risk_tier"]], on="member_sk", how="left")
        .groupby("risk_tier")["paid_amount"].sum().to_dict()
    )

    return {
        "baseline_year": baseline_year,
        "total_paid": float(yr["paid_amount"].sum()),
        "medical_paid": float(yr[yr["claim_type"] == "Medical"]["paid_amount"].sum()),
        "pharmacy_paid": float(yr[yr["claim_type"] == "Pharmacy"]["paid_amount"].sum()),
        "fraud_flagged_paid": float(yr[yr["is_fraud_truth"]]["paid_amount"].sum()),
        "claim_count": int(len(yr)),
        "cost_by_risk_tier": {k: float(v) for k, v in by_risk_tier.items()},
    }


def run_scenario(
    baseline: dict,
    volume_pct: float = 0.0,
    drug_price_pct: float = 0.0,
    reimbursement_pct: float = 0.0,
    fraud_rate_pct: float = 0.0,
    n_simulations: int = 2000,
    seed: int = 42,
) -> dict:
    """
    Deterministic point estimate + Monte Carlo uncertainty band.

    Financial model (documented, not a black box):
      new_medical  = medical_paid  * (1 + volume) * (1 + reimbursement)
      new_pharmacy = pharmacy_paid * (1 + volume) * (1 + drug_price) * (1 + reimbursement)
      new_total    = new_medical + new_pharmacy + (fraud_flagged_paid * fraud_rate_pct)

    Each input percentage is treated as a point estimate with +/-25% relative
    uncertainty in HOW CLEANLY it passes through to actual cost (real-world
    elasticity is never exactly the assumed number) -- that uncertainty is
    what the Monte Carlo simulation quantifies.
    """
    rng = np.random.default_rng(seed)

    v, d, r, f = volume_pct / 100, drug_price_pct / 100, reimbursement_pct / 100, fraud_rate_pct / 100

    # --- Point estimate (deterministic, the headline number) ---
    new_medical = baseline["medical_paid"] * (1 + v) * (1 + r)
    new_pharmacy = baseline["pharmacy_paid"] * (1 + v) * (1 + d) * (1 + r)
    fraud_delta = baseline["fraud_flagged_paid"] * f
    new_total = new_medical + new_pharmacy + fraud_delta
    dollar_impact = new_total - baseline["total_paid"]
    pct_impact = dollar_impact / baseline["total_paid"]

    # --- Monte Carlo: same formula, N draws with pass-through noise on each input ---
    v_draws = rng.normal(v, abs(v) * 0.25 + 0.005, n_simulations)
    d_draws = rng.normal(d, abs(d) * 0.25 + 0.005, n_simulations)
    r_draws = rng.normal(r, abs(r) * 0.25 + 0.005, n_simulations)
    f_draws = rng.normal(f, abs(f) * 0.25 + 0.005, n_simulations)

    sim_medical = baseline["medical_paid"] * (1 + v_draws) * (1 + r_draws)
    sim_pharmacy = baseline["pharmacy_paid"] * (1 + v_draws) * (1 + d_draws) * (1 + r_draws)
    sim_fraud_delta = baseline["fraud_flagged_paid"] * f_draws
    sim_total = sim_medical + sim_pharmacy + sim_fraud_delta
    sim_dollar_impact = sim_total - baseline["total_paid"]

    p10, p50, p90 = np.percentile(sim_dollar_impact, [10, 50, 90])

    # --- Risk impact: how does the dollar impact distribute across risk tiers? ---
    # Approximation: apply the same overall % impact proportionally to each
    # tier's current cost share -- a simplification documented here, not
    # hidden. A more precise version would re-run the Phase 3 risk model
    # per tier under the new assumptions; this is the fast, transparent
    # version appropriate for an interactive scenario tool.
    risk_impact = {
        tier: round(cost * pct_impact, 2)
        for tier, cost in baseline["cost_by_risk_tier"].items()
    }

    # --- Rule-based recommendation (deterministic, not LLM-generated -- see module docstring) ---
    abs_pct = abs(pct_impact)
    if abs_pct < 0.02:
        recommendation = "Immaterial impact. No action needed; monitor as part of standard reporting."
    elif abs_pct < 0.05:
        recommendation = "Moderate impact. Flag for the next quarterly business review; no immediate action required."
    elif abs_pct < 0.10:
        recommendation = "Material impact. Recommend a pricing and reserve review within 30 days."
    else:
        recommendation = "Significant impact. Escalate to finance/actuarial leadership for immediate review."

    return {
        "inputs": {
            "volume_pct": volume_pct, "drug_price_pct": drug_price_pct,
            "reimbursement_pct": reimbursement_pct, "fraud_rate_pct": fraud_rate_pct,
        },
        "baseline_total_paid": round(baseline["total_paid"], 2),
        "point_estimate": {
            "new_total_paid": round(new_total, 2),
            "dollar_impact": round(dollar_impact, 2),
            "pct_impact": round(pct_impact * 100, 2),
        },
        "monte_carlo_uncertainty": {
            "p10_dollar_impact": round(float(p10), 2),
            "p50_dollar_impact": round(float(p50), 2),
            "p90_dollar_impact": round(float(p90), 2),
            "n_simulations": n_simulations,
        },
        "risk_impact_by_tier": risk_impact,
        "recommendation": recommendation,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--volume-pct", type=float, default=0.0)
    parser.add_argument("--drug-price-pct", type=float, default=0.0)
    parser.add_argument("--reimbursement-pct", type=float, default=0.0)
    parser.add_argument("--fraud-rate-pct", type=float, default=0.0)
    args = parser.parse_args()

    baseline = load_baseline(Path(__file__).parent / args.data_dir)
    print("Baseline (2025):")
    print(json.dumps(baseline, indent=2))

    result = run_scenario(
        baseline,
        volume_pct=args.volume_pct,
        drug_price_pct=args.drug_price_pct,
        reimbursement_pct=args.reimbursement_pct,
        fraud_rate_pct=args.fraud_rate_pct,
    )
    print("\nScenario result:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()