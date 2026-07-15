"""
Phase 3, Model 4: Prospective Risk Scoring.

This is a PROSPECTIVE risk model, the same pattern real insurers/PBMs use
for risk adjustment (e.g., CMS-HCC): use a member's PRIOR PERIOD claims
history to predict their FUTURE PERIOD total cost. Concretely: 2024
utilization features -> predict 2025 total paid amount.

This is a deliberately different design from a same-period model (which
would just be predicting total_paid from total_paid -- meaningless). The
strict year-based feature/target split is what makes this a legitimate,
interview-defensible "risk score," not a data-leakage exercise.

Two-model ensemble (CatBoost + LightGBM), consistent with the fraud and
readmission models on this machine (XGBoost segfaults locally -- see
fraud_detection.py docstring).

Run:
    python risk_scoring.py --data-dir ../data
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split


def build_member_year_features(claims: pd.DataFrame, members: pd.DataFrame, diagnoses: pd.DataFrame, year: int) -> pd.DataFrame:
    """Aggregate one year of claims to member-level features."""
    yr = claims[claims["service_date"].dt.year == year].merge(
        diagnoses[["diagnosis_id", "is_chronic"]], on="diagnosis_id", how="left"
    )
    agg = yr.groupby("member_sk").agg(
        total_paid=("paid_amount", "sum"),
        claim_count=("claim_id", "nunique"),
        distinct_diagnoses=("diagnosis_id", "nunique"),
        chronic_claim_count=("is_chronic", "sum"),
        index_admission_count=("is_index_admission", "sum"),
        avg_days_to_adjudicate=("days_to_adjudicate", "mean"),
    ).reset_index()
    return agg


def build_features(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    claims = pd.read_csv(data_dir / "fact_claims.csv", parse_dates=["service_date"])
    members = pd.read_csv(data_dir / "dim_member.csv")
    diagnoses = pd.read_csv(data_dir / "dim_diagnosis.csv")

    # Features: strictly 2024. Target: strictly 2025. No overlap, no leakage.
    features_2024 = build_member_year_features(claims, members, diagnoses, 2024)
    features_2024.columns = ["member_sk"] + [f"prior_{c}" for c in features_2024.columns[1:]]

    target_2025 = claims[claims["service_date"].dt.year == 2025].groupby("member_sk")["paid_amount"].sum().reset_index()
    target_2025.columns = ["member_sk", "future_total_paid"]

    df = members[["member_sk", "risk_tier", "birth_year"]].merge(
        features_2024, on="member_sk", how="left"
    ).merge(target_2025, on="member_sk", how="left")

    # Members with no 2024 claims (shouldn't happen per data check, but defensive) get zero-filled prior utilization.
    prior_cols = [c for c in df.columns if c.startswith("prior_")]
    df[prior_cols] = df[prior_cols].fillna(0)
    df["future_total_paid"] = df["future_total_paid"].fillna(0)
    df["member_age_approx"] = 2025 - df["birth_year"]
    df["risk_tier_code"] = df["risk_tier"].astype("category").cat.codes

    feature_cols = prior_cols + ["member_age_approx", "risk_tier_code"]
    return df, feature_cols


def main(data_dir: Path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ecdsp_risk_scoring")

    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["future_total_paid"]

    print(f"Members: {len(df):,}")
    print(f"Mean 2025 cost: ${y.mean():,.2f}  |  Median: ${y.median():,.2f}  |  Std: ${y.std():,.2f}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    with mlflow.start_run(run_name="catboost_lgb_risk_ensemble"):
        models = {
            "catboost": CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05, verbose=False, random_state=42),
            "lightgbm": lgb.LGBMRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, verbose=-1, random_state=42),
        }

        test_preds = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            preds = np.clip(preds, 0, None)  # cost can't be negative
            test_preds[name] = preds

            mae = mean_absolute_error(y_test, preds)
            mape = mean_absolute_percentage_error(y_test.clip(lower=1), preds)  # avoid div-by-zero on $0-cost members
            r2 = r2_score(y_test, preds)
            mlflow.log_metric(f"{name}_mae", mae)
            mlflow.log_metric(f"{name}_mape", mape)
            mlflow.log_metric(f"{name}_r2", r2)
            print(f"  {name:10s} MAE=${mae:,.2f}  MAPE={mape:.1%}  R2={r2:.3f}")

        ensemble_preds = np.mean(list(test_preds.values()), axis=0)
        ensemble_mae = mean_absolute_error(y_test, ensemble_preds)
        ensemble_mape = mean_absolute_percentage_error(y_test.clip(lower=1), ensemble_preds)
        ensemble_r2 = r2_score(y_test, ensemble_preds)
        mlflow.log_metric("ensemble_mae", ensemble_mae)
        mlflow.log_metric("ensemble_mape", ensemble_mape)
        mlflow.log_metric("ensemble_r2", ensemble_r2)
        print(f"  {'ensemble':10s} MAE=${ensemble_mae:,.2f}  MAPE={ensemble_mape:.1%}  R2={ensemble_r2:.3f}")

        # Naive baseline: predict every member's 2025 cost as the training mean.
        naive_preds = np.full(len(y_test), y_train.mean())
        naive_mae = mean_absolute_error(y_test, naive_preds)
        naive_r2 = r2_score(y_test, naive_preds)
        mlflow.log_metric("naive_mae", naive_mae)
        mlflow.log_metric("naive_r2", naive_r2)
        print(f"  {'naive':10s} MAE=${naive_mae:,.2f}  R2={naive_r2:.3f}  (predict training-set mean for everyone)")

        # A stronger, fairer baseline: predict 2025 cost = 2024 cost (naive persistence).
        persistence_preds = X_test["prior_total_paid"].values
        persistence_mae = mean_absolute_error(y_test, persistence_preds)
        persistence_r2 = r2_score(y_test, persistence_preds)
        mlflow.log_metric("persistence_mae", persistence_mae)
        mlflow.log_metric("persistence_r2", persistence_r2)
        print(f"  {'persistence':10s} MAE=${persistence_mae:,.2f}  R2={persistence_r2:.3f}  (predict 2025 cost = 2024 cost)")

        explainer = shap.TreeExplainer(models["lightgbm"])
        shap_values = explainer.shap_values(X_test)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_features = sorted(zip(feature_cols, mean_abs_shap), key=lambda x: -x[1])[:5]
        print("\nTop 5 features by mean |SHAP value| (LightGBM):")
        for feat, val in top_features:
            print(f"  {feat}: {val:.2f}")
        mlflow.log_dict({f: round(float(v), 2) for f, v in top_features}, "top_shap_features.json")

    print("\nMLflow run logged (sqlite:///mlflow.db).")
    return {"ensemble_mae": ensemble_mae, "ensemble_r2": ensemble_r2}


def train_final_risk_model(data_dir: Path):
    """Train on ALL available member-year data for deployment."""
    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["future_total_paid"]

    models = {
        "catboost": CatBoostRegressor(iterations=200, depth=4, learning_rate=0.05, verbose=False, random_state=42),
        "lightgbm": lgb.LGBMRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, verbose=-1, random_state=42),
    }
    for model in models.values():
        model.fit(X, y)
    return models, feature_cols, df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    args = parser.parse_args()
    main(Path(__file__).parent / args.data_dir)