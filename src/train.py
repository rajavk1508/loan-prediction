"""Train and evaluate loan sanction amount regression models.

The saved model remains a scikit-learn Pipeline so the Streamlit app can load it
without changing its prediction interface. Metrics are written separately.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "loan_data.csv"
MODEL_DIR = BASE / "models"
MODEL_PATH = MODEL_DIR / "best_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"

TARGET = "Loan_Sanction_Amount"
NUMERIC_FEATURES = [
    "Credit_Score",
    "Property_Price",
    "Loan_Amount_Requested",
    "Number_of_Defaults",
    "Income",
]
CATEGORICAL_FEATURES = ["Property_Location", "Applicant_Location"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load data and fail early with actionable schema/quality errors."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run "
            "'python data/generate_sample_data.py' first, or provide data/loan_data.csv."
        )

    frame = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no rows.")

    X = frame[FEATURES].copy()
    y = pd.to_numeric(frame[TARGET], errors="coerce")
    if y.isna().any() or not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f"Target '{TARGET}' contains missing or non-finite values.")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are required for a meaningful train/test split.")

    return X, y


def build_pipeline(regressor) -> Pipeline:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", regressor)]
    )


def main() -> None:
    X, y = load_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=6, min_samples_leaf=13, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }

    cv_splits = min(5, len(X_train))
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
    results = {}
    best_name = None
    best_cv_mae = float("inf")
    best_pipeline = None

    for name, regressor in models.items():
        pipeline = build_pipeline(regressor)
        cv_mae_scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=None,
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics = {
            "cv_mae_mean": float(cv_mae_scores.mean()),
            "cv_mae_std": float(cv_mae_scores.std()),
            "test_mae": float(mean_absolute_error(y_test, predictions)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "test_r2": float(r2_score(y_test, predictions)),
        }
        results[name] = metrics
        print(
            f"{name}: CV MAE={metrics['cv_mae_mean']:.2f} "
            f"(+/- {metrics['cv_mae_std']:.2f}), "
            f"test MAE={metrics['test_mae']:.2f}, "
            f"test RMSE={metrics['test_rmse']:.2f}, "
            f"test R2={metrics['test_r2']:.4f}"
        )

        # Select by cross-validated MAE, not by a single holdout R² score.
        if metrics["cv_mae_mean"] < best_cv_mae:
            best_cv_mae = metrics["cv_mae_mean"]
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None and best_name is not None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    report = {
        "target": TARGET,
        "features": FEATURES,
        "rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selection_metric": "5-fold (or fewer when dataset is small) cross-validated MAE",
        "best_model": best_name,
        "models": results,
        "data_note": (
            "If this dataset was generated by generate_sample_data.py, these "
            "metrics measure performance on synthetic data only and do not "
            "demonstrate real-world lending performance."
        ),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSelected model: {best_name}")
    print(f"Saved pipeline: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
