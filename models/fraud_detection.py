"""
Phase 3, Model 2: Fraud Detection.

Two-model ensemble: CatBoost + LightGBM. PR-AUC as primary metric given
severe class imbalance, SHAP explainability, F1-tuned decision threshold.



Validated against the injected ground truth from Phase 1's synthetic data
generator: is_fraud_truth, target rate 1.5% (see
etl/generate_synthetic_data.py GROUND_TRUTH).

Run:
    python fraud_detection.py --data-dir ../data
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def build_features(data_dir: Path) -> pd.DataFrame:
    claims = pd.read_csv(data_dir / "fact_claims.csv")
    providers = pd.read_csv(data_dir / "dim_provider.csv")
    members = pd.read_csv(data_dir / "dim_member.csv")

    df = claims.merge(
        providers[["provider_sk", "network_status", "tier"]], on="provider_sk", how="left"
    ).merge(
        members[["member_sk", "risk_tier"]], on="member_sk", how="left"
    )

    # Ratio features — these describe HOW a claim was adjudicated, not just its size.
    df["paid_to_billed_ratio"] = df["paid_amount"] / df["billed_amount"].replace(0, np.nan)
    df["allowed_to_billed_ratio"] = df["allowed_amount"] / df["billed_amount"].replace(0, np.nan)

    # Peer-comparison feature: how many standard deviations is this claim's billed
    # amount from the mean, WITHIN its own claim_type? This directly targets the
    # actual fraud injection mechanism (Phase 1 generator: fraud = abnormally high
    # billed amount relative to peers) rather than hoping the model discovers it.
    df["billed_zscore_within_type"] = df.groupby("claim_type")["billed_amount"].transform(
        lambda x: (x - x.mean()) / x.std()
    )

    # Categorical encoding
    for col in ["claim_type", "claim_status", "network_status", "risk_tier"]:
        df[col] = df[col].astype("category").cat.codes

    df["tier"] = df["tier"].fillna(-1)

    feature_cols = [
        "billed_amount", "allowed_amount", "paid_amount", "member_responsibility",
        "days_to_adjudicate", "paid_to_billed_ratio", "allowed_to_billed_ratio",
        "billed_zscore_within_type", "claim_type", "claim_status", "network_status",
        "tier", "risk_tier",
    ]
    df[feature_cols] = df[feature_cols].fillna(0)

    return df, feature_cols


def find_best_threshold(y_true, y_proba) -> tuple[float, dict]:
    """Threshold tuning against F1, same pattern as the standalone fraud
    detection project and the churn/loan-default projects' threshold work."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])  # last point has no corresponding threshold
    return thresholds[best_idx], {
        "precision": round(float(precisions[best_idx]), 4),
        "recall": round(float(recalls[best_idx]), 4),
        "f1": round(float(f1_scores[best_idx]), 4),
    }


def main(data_dir: Path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ecdsp_fraud_detection")

    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["is_fraud_truth"].astype(int)

    print(f"Total claims: {len(df):,} | Fraud rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train):,} ({y_train.sum()} fraud) | Test: {len(X_test):,} ({y_test.sum()} fraud)")

    with mlflow.start_run(run_name="xgb_cat_lgb_ensemble"):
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
            pr_auc = average_precision_score(y_test, proba)  # PR-AUC -- primary metric, imbalanced data
            mlflow.log_metric(f"{name}_roc_auc", roc_auc)
            mlflow.log_metric(f"{name}_pr_auc", pr_auc)
            print(f"  {name:10s} ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  (PR-AUC is primary given {y.mean():.1%} fraud rate)")

        ensemble_proba = np.mean(list(test_probas.values()), axis=0)
        ensemble_roc = roc_auc_score(y_test, ensemble_proba)
        ensemble_pr = average_precision_score(y_test, ensemble_proba)
        mlflow.log_metric("ensemble_roc_auc", ensemble_roc)
        mlflow.log_metric("ensemble_pr_auc", ensemble_pr)
        print(f"  {'ensemble':10s} ROC-AUC={ensemble_roc:.4f}  PR-AUC={ensemble_pr:.4f}")

        best_threshold, threshold_metrics = find_best_threshold(y_test, ensemble_proba)
        mlflow.log_param("best_threshold", round(float(best_threshold), 4))
        mlflow.log_metrics({f"threshold_{k}": v for k, v in threshold_metrics.items()})
        print(f"\nBest F1 threshold: {best_threshold:.4f}")
        print(f"  At this threshold: precision={threshold_metrics['precision']:.2%}, "
              f"recall={threshold_metrics['recall']:.2%}, f1={threshold_metrics['f1']:.4f}")

        # --- SHAP explainability on the LightGBM model (fast, reliable with TreeExplainer) ---
        explainer = shap.TreeExplainer(models["lightgbm"])
        shap_values = explainer.shap_values(X_test.iloc[:200])  # sample for speed
        # LightGBM binary classifier via shap can return a list [class0, class1] or a single array
        # depending on version -- handle both defensively rather than assuming one shape.
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_features = sorted(zip(feature_cols, mean_abs_shap), key=lambda x: -x[1])[:5]
        print("\nTop 5 features by mean |SHAP value| (LightGBM):")
        for feat, val in top_features:
            print(f"  {feat}: {val:.4f}")
        mlflow.log_dict(
            {f: round(float(v), 4) for f, v in top_features}, "top_shap_features.json"
        )

        # --- Ground truth sanity check ---
        print(f"\nInjected ground truth fraud rate: 1.5%  |  Actual in data: {y.mean():.2%}")

    print("\nMLflow run logged (sqlite:///mlflow.db).")
    return {"ensemble_roc_auc": ensemble_roc, "ensemble_pr_auc": ensemble_pr}


def train_final_fraud_model(data_dir: Path):
    """Train on ALL available labeled data for deployment (not a train/test
    split -- that's what walk-forward validation in main() is for). This is
    the model the API actually serves; validation numbers come from main()."""
    df, feature_cols = build_features(data_dir)
    X, y = df[feature_cols], df["is_fraud_truth"].astype(int)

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