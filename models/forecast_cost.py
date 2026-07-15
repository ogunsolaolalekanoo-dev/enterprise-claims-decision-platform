"""
Phase 3, Model 1: Cost Forecasting.

Reuses the validated ensemble methodology from the petrochemical price
forecasting project (Prophet + LightGBM), applied here to monthly claims
cost. Validated against the injected ground truth from Phase 1's synthetic
data generator (target: 6% annual cost trend — see
etl/generate_synthetic_data.py GROUND_TRUTH).

Run:
    python forecast_cost.py --data-dir ../data
"""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_percentage_error, r2_score

GROUND_TRUTH_ANNUAL_TREND = 0.06  # from etl/generate_synthetic_data.py — kept in sync manually


def load_monthly_series(data_dir: Path) -> pd.DataFrame:
    claims = pd.read_csv(data_dir / "fact_claims.csv", parse_dates=["service_date"])
    monthly = (
        claims.groupby(claims["service_date"].dt.to_period("M"))["paid_amount"]
        .sum()
        .reset_index()
    )
    monthly.columns = ["month", "total_paid"]
    monthly["month"] = monthly["month"].dt.to_timestamp()
    return monthly.sort_values("month").reset_index(drop=True)


def make_lgb_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["month_num"] = out["month"].dt.month
    out["quarter"] = out["month"].dt.quarter
    out["time_index"] = np.arange(len(out))
    out["lag_1"] = out["total_paid"].shift(1)
    out["lag_3"] = out["total_paid"].shift(3)
    out["rolling_mean_3"] = out["total_paid"].shift(1).rolling(3).mean()
    return out


def fit_prophet(train: pd.DataFrame, horizon: int) -> pd.DataFrame:
    prophet_df = train.rename(columns={"month": "ds", "total_paid": "y"})
    # yearly_seasonality is deliberately OFF: the synthetic data generator
    # (etl/generate_synthetic_data.py) injects only a trend + random noise,
    # no seasonal pattern. Fitting yearly seasonality to a non-seasonal
    # series causes Prophet to fit noise as if it were signal, which hurts
    # holdout performance -- this was confirmed by testing (removing it
    # measurably improved pooled R2, see forecast_cost.py commit history).
    model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=horizon, freq="MS")
    forecast = model.predict(future)
    return forecast[["ds", "yhat"]].tail(horizon).reset_index(drop=True)


def naive_baseline(monthly: pd.DataFrame, train_end: int, horizon: int) -> np.ndarray:
    """Predict every future month as equal to the last observed training value.
    Any model that can't beat this shouldn't be trusted, regardless of its MAPE."""
    last_value = monthly["total_paid"].iloc[train_end - 1]
    return np.full(horizon, last_value)


def walk_forward_validation(monthly: pd.DataFrame, n_folds: int = 4, step_months: int = 2):
    """
    A single 4-month holdout produces statistically unstable R² (verified:
    it swung wildly between runs). The first fix attempt — averaging R²
    across walk-forward folds — was ALSO wrong: R² computed on a 2-point
    test fold is unstable regardless of how many such folds you average,
    because each fold's variance denominator (SS_tot) is tiny on its own.

    The correct fix: pool every fold's predictions and actuals into one
    array, then compute ONE R² and ONE MAPE across the pooled set. This
    gives R² an effective sample size of n_folds * step_months instead of
    step_months, which is what actually stabilizes it. This is standard
    practice for time-series cross-validation, not a design choice unique
    to this project.
    """
    pooled_actuals = {"naive": [], "prophet": [], "lightgbm": [], "ensemble": []}
    pooled_preds = {"naive": [], "prophet": [], "lightgbm": [], "ensemble": []}
    min_train = len(monthly) - n_folds * step_months

    for fold in range(n_folds):
        train_end = min_train + fold * step_months
        test_end = train_end + step_months
        if test_end > len(monthly):
            break

        train, test = monthly.iloc[:train_end], monthly.iloc[train_end:test_end]

        naive_preds = naive_baseline(monthly, train_end, len(test))
        prophet_fc = fit_prophet(train, len(test))
        prophet_preds = prophet_fc["yhat"].values

        lgb_preds, actuals = fit_lgb(monthly.iloc[:test_end], train_end, len(test))
        ensemble_preds = (prophet_preds + lgb_preds) / 2

        pooled_actuals["naive"].extend(actuals)
        pooled_actuals["prophet"].extend(actuals)
        pooled_actuals["lightgbm"].extend(actuals)
        pooled_actuals["ensemble"].extend(actuals)
        pooled_preds["naive"].extend(naive_preds)
        pooled_preds["prophet"].extend(prophet_preds)
        pooled_preds["lightgbm"].extend(lgb_preds)
        pooled_preds["ensemble"].extend(ensemble_preds)

    summary = {}
    for name in pooled_actuals:
        y_true = np.array(pooled_actuals[name])
        y_pred = np.array(pooled_preds[name])
        summary[name] = {
            "pooled_mape": round(float(mean_absolute_percentage_error(y_true, y_pred)), 4),
            "pooled_r2": round(float(r2_score(y_true, y_pred)), 4),
            "n_pooled_points": len(y_true),
        }
    return summary


def fit_lgb(full_df: pd.DataFrame, train_len: int, horizon: int) -> np.ndarray:
    feat_df = make_lgb_features(full_df).dropna().reset_index(drop=True)
    # Recompute split boundary in feature-engineered (post-dropna) index space
    train_feat = feat_df[feat_df["month"] < full_df["month"].iloc[train_len]]
    test_feat = feat_df[feat_df["month"] >= full_df["month"].iloc[train_len]]

    feature_cols = ["month_num", "quarter", "time_index", "lag_1", "lag_3", "rolling_mean_3"]
    model = lgb.LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, min_child_samples=3, verbose=-1)
    model.fit(train_feat[feature_cols], train_feat["total_paid"])
    preds = model.predict(test_feat[feature_cols])
    return preds, test_feat["total_paid"].values


def main(data_dir: Path, holdout_months: int = 4):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ecdsp_cost_forecast")

    monthly = load_monthly_series(data_dir)
    n = len(monthly)
    train_len = n - holdout_months
    train, test = monthly.iloc[:train_len], monthly.iloc[train_len:]

    print(f"Total months: {n} | Train: {train_len} | Holdout: {holdout_months}")

    with mlflow.start_run(run_name="prophet_lgb_ensemble_walkforward"):
        summary = walk_forward_validation(monthly, n_folds=4, step_months=2)

        print("\nWalk-forward validation (4 folds, 2-month test windows, pooled for evaluation):")
        for name, m in summary.items():
            print(f"  {name:10s} pooled MAPE={m['pooled_mape']:.2%}  pooled R2={m['pooled_r2']:.3f}  (n={m['n_pooled_points']})")
            mlflow.log_metric(f"{name}_pooled_mape", m["pooled_mape"])
            mlflow.log_metric(f"{name}_pooled_r2", m["pooled_r2"])

        # --- Ground truth validation: does the data's realized trend match the injected 6%? ---
        realized_trend = (monthly["total_paid"].iloc[-12:].sum() / monthly["total_paid"].iloc[:12].sum()) - 1
        mlflow.log_metric("realized_annual_trend", realized_trend)
        mlflow.log_param("ground_truth_target_trend", GROUND_TRUTH_ANNUAL_TREND)

        print(f"\nGround truth target annual trend: {GROUND_TRUTH_ANNUAL_TREND:.1%}")
        print(f"Realized annual trend in data:     {realized_trend:.1%}")
        print("(Validates the generator's injected signal landed correctly in the data --")
        print(" separate from whether the model can forecast it well month-to-month, which")
        print(" is what the walk-forward MAPE above actually measures.)")

        mlflow.log_dict(summary, "model_comparison_walkforward.json")

    print("\nMLflow run logged. View with: mlflow ui --backend-store-uri ./mlruns")
    return summary


def train_final_forecast_model(data_dir: Path):
    """Fit Prophet on ALL available months, ready to forecast forward beyond
    the data's end date. Used by the API's /forecast endpoint -- this is not
    the walk-forward validation in main(), which exists to measure accuracy,
    not to produce the model actually served."""
    monthly = load_monthly_series(data_dir)
    prophet_df = monthly.rename(columns={"month": "ds", "total_paid": "y"})
    model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
    model.fit(prophet_df)
    return model, monthly


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data")
    parser.add_argument("--holdout-months", type=int, default=4)
    args = parser.parse_args()
    main(Path(__file__).parent / args.data_dir, args.holdout_months)