"""Train an approval/rejection classifier from an authorized labeled dataset.

Expected target: Loan_Status with values Approved/Rejected (or Y/N).
The classifier intentionally excludes location fields to avoid using geography
as a credit-decision proxy. Metrics on generated demo labels are not real-world
credit-risk evidence.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
DATA_PATH = BASE / "data" / "loan_data.csv"
MODEL_DIR = BASE / "models"
MODEL_PATH = MODEL_DIR / "approval_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "approval_metrics.json"

FEATURES = [
    "Credit_Score",
    "Property_Price",
    "Loan_Amount_Requested",
    "Number_of_Defaults",
    "Income",
]
TARGET = "Loan_Status"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run data/generate_sample_data.py first."
        )
    df = pd.read_csv(DATA_PATH)
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(
            f"Missing columns: {', '.join(missing)}. "
            "Provide a labeled Loan_Status column (Approved/Rejected or Y/N)."
        )
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().all(axis=1).any():
        raise ValueError("Some rows have no usable numeric feature values.")
    raw_y = df[TARGET].astype(str).str.strip().str.lower()
    mapping = {
        "approved": 1, "approve": 1, "yes": 1, "y": 1, "1": 1,
        "rejected": 0, "reject": 0, "no": 0, "n": 0, "0": 0,
    }
    y = raw_y.map(mapping)
    if y.isna().any():
        values = sorted(raw_y[y.isna()].unique().tolist())
        raise ValueError(f"Unsupported Loan_Status labels: {values}")
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Need both approval classes with at least 5 examples each.")
    return X, y.astype(int)


def build_pipeline(classifier) -> Pipeline:
    prep = ColumnTransformer(
        [("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), FEATURES)]
    )
    return Pipeline([("preprocessor", prep), ("classifier", classifier)])


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
    }
    splits = min(5, int(y_train.value_counts().min()))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    results = {}
    best_name, best_score, best_pipeline = None, -float("inf"), None

    for name, estimator in candidates.items():
        pipeline = build_pipeline(estimator)
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=None
        )
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        probability = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
            "test_roc_auc": float(roc_auc_score(y_test, probability)),
            "test_accuracy": float(accuracy_score(y_test, predicted)),
            "test_precision": float(precision_score(y_test, predicted, zero_division=0)),
            "test_recall": float(recall_score(y_test, predicted, zero_division=0)),
            "test_f1": float(f1_score(y_test, predicted, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
            "classification_report": classification_report(
                y_test, predicted, labels=[0, 1],
                target_names=["Rejected", "Approved"], output_dict=True,
                zero_division=0
            ),
        }
        results[name] = metrics
        print(
            f"{name}: CV ROC-AUC={metrics['cv_roc_auc_mean']:.3f}, "
            f"test ROC-AUC={metrics['test_roc_auc']:.3f}, "
            f"F1={metrics['test_f1']:.3f}, accuracy={metrics['test_accuracy']:.3f}"
        )
        if metrics["cv_roc_auc_mean"] > best_score:
            best_name, best_score, best_pipeline = name, metrics["cv_roc_auc_mean"], pipeline

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    report = {
        "target": TARGET,
        "features": FEATURES,
        "rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selection_metric": "stratified cross-validated ROC-AUC",
        "best_model": best_name,
        "models": results,
        "data_note": (
            "Generated approval labels are rule-based synthetic examples. "
            "These scores do not represent real lending performance."
        ),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Selected model: {best_name}")
    print(f"Saved pipeline: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
