"""
Trains all four Phase 3 models on full data and saves them to models/artifacts/
for the Phase 5 API to load at startup, instead of retraining on every request
(which would make every API call take 10-30+ seconds -- unacceptable for an
interactive decision-support tool).

Run this once after any data regeneration, before starting the API:
    python train_all.py --data-dir ../data
"""

import argparse
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).parent))

from forecast_cost import train_final_forecast_model
from fraud_detection import train_final_fraud_model
from readmission_prediction import train_final_readmission_model
from risk_scoring import train_final_risk_model


def main(data_dir: Path, artifacts_dir: Path):
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("Training forecast model (Prophet, all months)...")
    prophet_model, monthly_df = train_final_forecast_model(data_dir)
    joblib.dump({"model": prophet_model, "monthly_df": monthly_df}, artifacts_dir / "forecast.joblib")
    print(f"  saved -> {artifacts_dir / 'forecast.joblib'}")

    print("Training fraud detection model (CatBoost + LightGBM)...")
    fraud_models, fraud_features = train_final_fraud_model(data_dir)
    joblib.dump({"models": fraud_models, "feature_cols": fraud_features}, artifacts_dir / "fraud.joblib")
    print(f"  saved -> {artifacts_dir / 'fraud.joblib'}")

    print("Training readmission model (CatBoost + LightGBM)...")
    readmit_models, readmit_features = train_final_readmission_model(data_dir)
    joblib.dump({"models": readmit_models, "feature_cols": readmit_features}, artifacts_dir / "readmission.joblib")
    print(f"  saved -> {artifacts_dir / 'readmission.joblib'}")

    print("Training risk scoring model (CatBoost + LightGBM)...")
    risk_models, risk_features, risk_df = train_final_risk_model(data_dir)
    joblib.dump(
        {"models": risk_models, "feature_cols": risk_features, "member_df": risk_df},
        artifacts_dir / "risk.joblib",
    )
    print(f"  saved -> {artifacts_dir / 'risk.joblib'}")

    print("\nAll four models trained and saved. The API will load these at startup.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    args = parser.parse_args()
    main(Path(__file__).parent / args.data_dir, Path(__file__).parent / args.artifacts_dir)