"""
Phase 6: Executive Decision-Support Dashboard.

Calls the Phase 5 API exclusively -- never touches the database or the
trained models directly. This is the same single-source-of-truth design
principle from ARCHITECTURE.md Section 2.

Visual identity: deep navy + brass/gold "actuarial ledger" aesthetic --
built for an audience of finance/actuarial/underwriting leadership
reviewing real dollar figures, not a consumer app. Serif display type
(Lora) for the editorial, annual-report feel; clean sans (Inter) for
body/UI; monospace (IBM Plex Mono) for tabular figures so decimal points
align and numbers read as data, not prose.

Run (with the API already running separately on port 8000):
    streamlit run app.py
"""

import requests
import streamlit as st
import plotly.graph_objects as go
import pandas as pd

import os

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Claims Decision Support Platform", layout="wide", initial_sidebar_state="expanded")

# ============================================================
# THEME
# ============================================================
NAVY_DARK = "#0F2340"
NAVY = "#1B3A63"
GOLD = "#B8862E"
RED = "#9C3B2E"
GREEN = "#3C6E47"
BG = "#F4F5F7"
CARD_BG = "#FFFFFF"
TEXT_DARK = "#1A1E26"
TEXT_MUTED = "#5B6472"
BORDER = "#DDE1E7"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

.stApp {{ background-color: {BG}; }}

h1, h2, h3 {{
    font-family: 'Lora', serif !important;
    color: {NAVY_DARK} !important;
    letter-spacing: -0.01em;
}}
h1 {{ font-weight: 700 !important; border-bottom: 2px solid {GOLD}; padding-bottom: 0.4rem; }}

section[data-testid="stSidebar"] {{
    background-color: {NAVY_DARK};
}}
section[data-testid="stSidebar"] * {{ color: #E8ECF2 !important; }}
section[data-testid="stSidebar"] h1 {{
    font-family: 'Lora', serif !important;
    border-bottom: 2px solid {GOLD};
    padding-bottom: 0.6rem;
    font-size: 1.4rem !important;
    color: #FFFFFF !important;
}}
section[data-testid="stSidebar"] label {{ font-family: 'Inter', sans-serif !important; }}
div[role="radiogroup"] label span {{ color: #E8ECF2 !important; }}

div[data-testid="stMetric"] {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-left: 4px solid {GOLD};
    border-radius: 4px;
    padding: 1rem 1.2rem;
}}
div[data-testid="stMetricValue"] {{
    font-family: 'IBM Plex Mono', monospace !important;
    color: {NAVY_DARK} !important;
    font-weight: 600 !important;
}}
div[data-testid="stMetricLabel"] {{
    font-family: 'Inter', sans-serif !important;
    color: {TEXT_MUTED} !important;
    text-transform: uppercase;
    font-size: 0.72rem !important;
    letter-spacing: 0.05em;
}}

[data-testid="stDataFrame"] {{ font-family: 'IBM Plex Mono', monospace !important; }}

.stCaption, small {{ color: {TEXT_MUTED} !important; }}

/* Signature element: the scenario recommendation as a stamped decision memo */
.memo-box {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 1.4rem 1.6rem;
    margin-top: 0.5rem;
    position: relative;
}}
.memo-header {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: {TEXT_MUTED};
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
    display: flex;
    justify-content: space-between;
}}
.memo-verdict {{
    font-family: 'Lora', serif;
    font-weight: 600;
    font-size: 1.15rem;
    margin: 0;
}}
.memo-stamp {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.25rem 0.6rem;
    border-radius: 3px;
    border: 1.5px solid currentColor;
}}
</style>
""", unsafe_allow_html=True)

CHART_FONT = dict(family="Inter, sans-serif", color=TEXT_DARK)


def api_get(path: str, params: dict = None):
    try:
        resp = requests.get(f"{API_BASE}{path}", params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {API_BASE}. Is it running? (`uvicorn main:app --port 8000` from the `api/` folder)")
        st.stop()
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")
        st.stop()


def api_post(path: str, json_body: dict):
    try:
        resp = requests.post(f"{API_BASE}{path}", json=json_body, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {API_BASE}. Is it running?")
        st.stop()
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e}")
        st.stop()


def style_fig(fig, height=400):
    fig.update_layout(
        font=CHART_FONT, height=height, plot_bgcolor=CARD_BG, paper_bgcolor=CARD_BG,
        margin=dict(t=30, l=10, r=10, b=10),
        xaxis=dict(gridcolor=BORDER, showline=True, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, showline=True, linecolor=BORDER),
    )
    return fig


st.sidebar.title("Claims Decision Support")
page = st.sidebar.radio(
    "View",
    ["Executive Overview", "Risk & Forecast", "Scenario Analysis", "Fraud & Claims Quality", "Executive Summary"],
    label_visibility="collapsed",
)


# ============================================================
# PAGE 1: Executive Overview
# ============================================================
if page == "Executive Overview":
    st.title("Executive Overview")
    data = api_get("/dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Paid (2025)", f"${data['total_paid']:,.0f}")
    col2.metric("Claim Count", f"{data['claim_count']:,}")
    col3.metric("Fraud-Flagged %", f"{data['fraud_flagged_pct_of_total']}%")
    col4.metric(
        "30-Day Readmission Rate",
        f"{data['readmission_rate_pct']}%" if data["readmission_rate_pct"] is not None else "N/A",
    )

    col5, col6 = st.columns(2)
    col5.metric("Medical Paid", f"${data['medical_paid']:,.0f}")
    col6.metric("Pharmacy Paid", f"${data['pharmacy_paid']:,.0f}")

    st.subheader("Cost by Risk Tier")
    tier_df = pd.DataFrame(
        list(data["cost_by_risk_tier"].items()), columns=["Risk Tier", "Total Paid"]
    ).sort_values("Total Paid", ascending=False)
    fig = go.Figure(go.Bar(x=tier_df["Risk Tier"], y=tier_df["Total Paid"], marker_color=NAVY))
    fig.update_layout(yaxis_title="Total Paid ($)")
    st.plotly_chart(style_fig(fig), use_container_width=True)


# ============================================================
# PAGE 2: Risk & Forecast
# ============================================================
elif page == "Risk & Forecast":
    st.title("Risk & Forecast")

    st.subheader("Cost Forecast")
    months = st.slider("Months ahead", 1, 24, 6)
    fc = api_get("/forecast", params={"months_ahead": months})
    fc_df = pd.DataFrame(fc["forecast"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["upper_bound"], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(
        x=fc_df["month"], y=fc_df["lower_bound"], fill="tonexty", fillcolor="rgba(184,134,46,0.15)",
        line=dict(width=0), name="Confidence interval",
    ))
    fig.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["predicted_cost"], line=dict(color=NAVY, width=3), name="Forecast"))
    fig.update_layout(yaxis_title="Predicted Cost ($)")
    st.plotly_chart(style_fig(fig), use_container_width=True)
    st.caption(
        "Forecast confidence widens with horizon, and — per this project's documented "
        "limitation — small-scale synthetic data makes month-to-month trend noisy relative "
        "to the underlying signal. Treat as directional, not precise."
    )

    st.divider()
    st.subheader("Member Risk Lookup")
    member_id = st.text_input("Member ID (e.g. 1, or MBR000001)", value="1")
    if st.button("Look up risk score"):
        risk = api_get(f"/risk/{member_id}")
        st.metric("Predicted 2025 Cost", f"${risk['predicted_2025_cost']:,.2f}")
        drivers_df = pd.DataFrame(risk["top_risk_drivers"])
        fig2 = go.Figure(go.Bar(
            x=drivers_df["shap_contribution"], y=drivers_df["feature"], orientation="h",
            marker_color=[RED if v > 0 else NAVY for v in drivers_df["shap_contribution"]],
        ))
        fig2.update_layout(title="Top Risk Drivers (SHAP)", xaxis_title="Contribution to predicted cost ($)")
        st.plotly_chart(style_fig(fig2, height=350), use_container_width=True)


# ============================================================
# PAGE 3: Scenario Analysis
# ============================================================
elif page == "Scenario Analysis":
    st.title("Scenario Analysis")
    st.caption('Answers "what happens if..." questions against the real 2025 baseline.')

    col1, col2 = st.columns(2)
    with col1:
        volume_pct = st.slider("Claim volume change (%)", -30, 50, 0)
        drug_price_pct = st.slider("Drug price change (%)", -20, 40, 0)
    with col2:
        reimbursement_pct = st.slider("Reimbursement rate change (%)", -20, 20, 0)
        fraud_rate_pct = st.slider("Fraud rate change (%)", -50, 100, 0)

    result = api_post("/scenario", {
        "volume_pct": volume_pct, "drug_price_pct": drug_price_pct,
        "reimbursement_pct": reimbursement_pct, "fraud_rate_pct": fraud_rate_pct,
    })

    st.divider()
    col3, col4, col5 = st.columns(3)
    col3.metric("Baseline Total Paid", f"${result['baseline_total_paid']:,.0f}")
    col4.metric(
        "New Total Paid", f"${result['point_estimate']['new_total_paid']:,.0f}",
        delta=f"{result['point_estimate']['pct_impact']}%",
    )
    col5.metric("Dollar Impact (point estimate)", f"${result['point_estimate']['dollar_impact']:,.0f}")

    st.subheader("Uncertainty Range (Monte Carlo, 2,000 simulations)")
    mc = result["monte_carlo_uncertainty"]
    fig = go.Figure(go.Bar(
        x=["P10 (optimistic)", "P50 (median)", "P90 (pessimistic)"],
        y=[mc["p10_dollar_impact"], mc["p50_dollar_impact"], mc["p90_dollar_impact"]],
        marker_color=[GREEN, NAVY, RED],
    ))
    fig.update_layout(yaxis_title="Dollar Impact ($)")
    st.plotly_chart(style_fig(fig, height=350), use_container_width=True)

    st.subheader("Impact by Risk Tier")
    risk_df = pd.DataFrame(list(result["risk_impact_by_tier"].items()), columns=["Risk Tier", "Dollar Impact"])
    fig2 = go.Figure(go.Bar(x=risk_df["Risk Tier"], y=risk_df["Dollar Impact"], marker_color=GOLD))
    fig2.update_layout(yaxis_title="Dollar Impact ($)")
    st.plotly_chart(style_fig(fig2, height=350), use_container_width=True)

    # --- Signature element: the recommendation as a stamped decision memo ---
    st.divider()
    abs_pct = abs(result["point_estimate"]["pct_impact"])
    if abs_pct >= 10:
        stamp_color, stamp_text = RED, "Escalate"
    elif abs_pct >= 5:
        stamp_color, stamp_text = GOLD, "Review"
    elif abs_pct >= 2:
        stamp_color, stamp_text = NAVY, "Monitor"
    else:
        stamp_color, stamp_text = GREEN, "No Action"

    st.markdown(f"""
    <div class="memo-box" style="border-left: 5px solid {stamp_color};">
        <div class="memo-header">
            <span>Decision Memo &middot; Scenario Impact Assessment</span>
            <span>{abs_pct:.1f}% baseline impact</span>
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <p class="memo-verdict">{result['recommendation']}</p>
            <span class="memo-stamp" style="color:{stamp_color};">{stamp_text}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 4: Fraud & Claims Quality
# ============================================================
elif page == "Fraud & Claims Quality":
    st.title("Fraud & Claims Quality")

    threshold = st.slider(
        "Fraud probability threshold", 0.0, 1.0, 0.7, 0.05,
        help="Default 0.7 approximates this model's tuned F1-optimal threshold. "
             "0.5 is NOT well-calibrated for this model (flags ~20% of claims).",
    )
    top_n = st.slider("Number of claims to show", 5, 100, 20)

    result = api_get("/fraud", params={"threshold": threshold, "top_n": top_n})
    st.metric("Total Claims Flagged at This Threshold", f"{result['n_flagged']:,}")

    if result["flagged_claims"]:
        df = pd.DataFrame(result["flagged_claims"])
        st.dataframe(
            df.style.format({
                "fraud_probability": "{:.1%}", "billed_amount": "${:,.2f}", "billed_zscore_within_type": "{:.2f}",
            }),
            use_container_width=True,
        )
        st.caption(
            "billed_zscore_within_type is the top SHAP driver identified during model "
            "development -- it measures how far a claim's billed amount is from the "
            "typical amount for its claim type."
        )
    else:
        st.info("No claims flagged at this threshold.")


# ============================================================
# PAGE 5: Executive Summary
# ============================================================
elif page == "Executive Summary":
    st.title("Executive Summary")
    result = api_get("/executive-summary")

    st.markdown(f"""
    <div class="memo-box" style="border-left: 5px solid {NAVY};">
        <div class="memo-header"><span>Generated Executive Brief</span></div>
        <p class="memo-verdict" style="font-size:1.05rem; line-height:1.6;">{result['summary']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    data = result["supporting_data"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Paid", f"${data['total_paid']:,.0f}")
    col2.metric("Fraud-Flagged %", f"{data['fraud_flagged_pct_of_total']}%")
    col3.metric(
        "Readmission Rate",
        f"{data['readmission_rate_pct']}%" if data["readmission_rate_pct"] is not None else "N/A",
    )

    st.caption(
        "This summary is generated by rule-based logic (see api/main.py), not an LLM -- "
        "deterministic, testable, and reproducible on every call."
    )