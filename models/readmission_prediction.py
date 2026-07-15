"""
Phase 3, Model 3: 30-Day Readmission Prediction.

Population: index inpatient admissions only (is_index_admission == True).
Target: is_readmission_truth -- was this admission followed by a genuine
30-day readmission? Injected ground truth target rate: 12% (see
etl/generate_synthetic_data.py GROUND_TRUTH), weighted by member risk_tier
and chronic-diagnosis status so the label is genuinely learnable, not noise
(verified during generator development -- see generator comments).

Two-model ensemble (CatBoost + LightGBM), matching the fraud detection
model's approach on this machine (XGBoost segfaults locally due to a
libomp/MKL conflict -- see fraud_detection.py docstring for the full story).

Run:
    python readmission_prediction.py --data-dir ../data
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split


def build_features(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    claims = pd.read_csv(data_dir / "fact_claims.csv")
    members = pd.read_csv(data_dir / "dim_member.csv")
    diagnoses = pd.read_csv(data_dir / "dim_diagnosis.csv")
    providers = pd.read_csv(data_dir / "dim_provider.csv")

    index_adm = claims[claims["is_index_admission"]].copy()
    df = (
        index_adm.merge(members[["member_sk", "risk_tier", "birth_year"]], on="member_sk", how="left")
        .merge(diagnoses[["diagnosis_id", "is_chronic"]], on="diagnosis_id", how="left")
        .merge(providers[["provider_sk", "network_status", "tier"]], on="provider_sk", how="left")
    )

    df["member_age_approx"] = 2025 - df["birth_year"]

    for col in ["risk_tier", "claim_status", "network_status"]:
        df[col] = df[col].astype("category").cat.codes
    df["is_chronic"] = df["is_chronic"].fillna(False).astype(int)
    df["tier"] = df["tier"].fillna(-1)

    feature_cols = [
        "billed_amount", "allowed_amount", "paid_amount", "member_responsibility",
        "days_to_adjudicate", "risk_tier", "is_chronic", "member_age_approx",
        "network_status", "tier", "claim_status",
    ]
    df[feature_cols] = df[feature_cols].fillna(0)
    return df, feature_cols


def find_best_threshold(y_true, y_proba) -> tuple[float, dict]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])
    return thresholds[best_idx], {
        "precision": round(float(precisions[best_idx]), 4),
        "recall": round(float(recalls[best_idx]), 4),
        "f1": round(float(f1_scores[best_idx]), 4),
    }


def main(data_dir: Path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ecdsp_readmission_prediction")

    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["is_readmission_truth"].astype(int)

    print(f"Index admissions: {len(df):,} | Readmission rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train):,} ({y_train.sum()} readmit) | Test: {len(X_test):,} ({y_test.sum()} readmit)")

    with mlflow.start_run(run_name="catboost_lgb_ensemble"):
        models = {
            "catboost": CatBoostClassifier(
                iterations=200, depth=4, learning_rate=0.05,
                auto_class_weights="Balanced", verbose=False, random_state=42,
            ),
            "lightgbm": lgb.LGBMClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                class_weight="balanced", verbose=-1, random_state=42,
            ),
        }

        test_probas = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            test_probas[name] = proba
            roc_auc = roc_auc_score(y_test, proba)
            pr_auc = average_precision_score(y_test, proba)
            mlflow.log_metric(f"{name}_roc_auc", roc_auc)
            mlflow.log_metric(f"{name}_pr_auc", pr_auc)
            print(f"  {name:10s} ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}")

        ensemble_proba = np.mean(list(test_probas.values()), axis=0)
        ensemble_roc = roc_auc_score(y_test, ensemble_proba)
        ensemble_pr = average_precision_score(y_test, ensemble_proba)
        mlflow.log_metric("ensemble_roc_auc", ensemble_roc)
        mlflow.log_metric("ensemble_pr_auc", ensemble_pr)
        print(f"  {'ensemble':10s} ROC-AUC={ensemble_roc:.4f}  PR-AUC={ensemble_pr:.4f}")
        random_baseline_pr = y.mean()
        print(f"  (random-classifier PR-AUC baseline for this prevalence = {random_baseline_pr:.4f})")

        best_threshold, threshold_metrics = find_best_threshold(y_test, ensemble_proba)
        mlflow.log_param("best_threshold", round(float(best_threshold), 4))
        mlflow.log_metrics({f"threshold_{k}": v for k, v in threshold_metrics.items()})
        print(f"\nBest F1 threshold: {best_threshold:.4f}")
        print(f"  precision={threshold_metrics['precision']:.2%}  recall={threshold_metrics['recall']:.2%}  f1={threshold_metrics['f1']:.4f}")

        explainer = shap.TreeExplainer(models["lightgbm"])
        shap_values = explainer.shap_values(X_test)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_features = sorted(zip(feature_cols, mean_abs_shap), key=lambda x: -x[1])[:5]
        print("\nTop 5 features by mean |SHAP value| (LightGBM):")
        for feat, val in top_features:
            print(f"  {feat}: {val:.4f}")
        mlflow.log_dict({f: round(float(v), 4) for f, v in top_features}, "top_shap_features.json")

        print(f"\nInjected ground truth readmission rate: 12.0%  |  Actual in data: {y.mean():.2%}")

    print("\nMLflow run logged (sqlite:///mlflow.db).")
    return {"ensemble_roc_auc": ensemble_roc, "ensemble_pr_auc": ensemble_pr}


def train_final_readmission_model(data_dir: Path):
    """Train on ALL available labeled data for deployment."""
    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["is_readmission_truth"].astype(int)

    models = {
        "catboost": CatBoostClassifier(
            iterations=200, depth=4, learning_rate=0.05,
            auto_class_weights="Balanced", verbose=False, random_state=42,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            class_weight="balanced", verbose=-1, random_state=42,
        ),
    }
    for model in models.values():
        model.fit(X, y)
    return models, feature_cols


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    args = parser.parse_args()
    main(Path(__file__).parent / args.data_dir)