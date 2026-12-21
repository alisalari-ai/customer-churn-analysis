"""
train.py
========
Loads / generates the churn dataset, preprocesses features,
trains both a Logistic-Regression and a Random-Forest classifier,
prints a full evaluation report, and saves an evaluation summary
to JSON.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Allow running from project root **or** from inside src/
sys.path.insert(0, os.path.dirname(__file__))
from data_generator import generate_churn_dataset   # noqa: E402

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ── helpers ───────────────────────────────────────────────────────────────
def load_data(csv_path: str | None = None) -> pd.DataFrame:
    """Return the churn DataFrame – from CSV if it exists, else generate."""
    if csv_path and os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return generate_churn_dataset(random_state=RANDOM_STATE)


def preprocess(
    df: pd.DataFrame,
) -> tuple:
    """
    Encode categorical columns with LabelEncoder, scale numerics with
    StandardScaler, and return (X_train, X_test, y_train, y_test,
    preprocessor_pipeline).
    """
    feature_cols = [c for c in df.columns if c != "churn"]
    cat_cols = df[feature_cols].select_dtypes(include="object").columns.tolist()
    num_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()

    # ── encode ────────────────────────────────────────────────────────────
    encoders = {}
    df_enc = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col])
        encoders[col] = le

    X = df_enc[feature_cols]
    y = df_enc["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # ── scale ─────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, encoders


def evaluate(name: str, y_true, y_pred, y_prob) -> dict:
    """Return a metrics dict for one model."""
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1_score": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
    }


def main():
    # ── data ──────────────────────────────────────────────────────────────
    csv_path = os.path.join(os.path.dirname(__file__), "churn_data.csv")
    df = load_data(csv_path)
    print(f"Dataset shape : {df.shape}")
    print(f"Churn rate    : {df['churn'].mean():.2%}\n")

    X_train, X_test, y_train, y_test, encoders = preprocess(df)

    # ── Logistic Regression ──────────────────────────────────────────────
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE)),
    ])
    # data already scaled by preprocess() – re-fit pipeline on raw-scale
    # to keep a single clean interface
    lr_pipeline = Pipeline([
        ("clf", LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE)),
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)
    lr_prob = lr_pipeline.predict_proba(X_test)[:, 1]

    print("=" * 60)
    print("Logistic Regression")
    print("=" * 60)
    print(classification_report(y_test, lr_pred))
    lr_metrics = evaluate("LogisticRegression", y_test, lr_pred, lr_prob)
    for k, v in lr_metrics.items():
        if k != "model":
            print(f"  {k:>12s}: {v}")

    # ── Random Forest ────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=RANDOM_STATE
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_prob = rf.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 60)
    print("Random Forest")
    print("=" * 60)
    print(classification_report(y_test, rf_pred))
    rf_metrics = evaluate("RandomForest", y_test, rf_pred, rf_prob)
    for k, v in rf_metrics.items():
        if k != "model":
            print(f"  {k:>12s}: {v}")

    # ── feature importance (Random Forest) ────────────────────────────────
    feature_names = [c for c in df.columns if c != "churn"]
    importances = sorted(
        zip(feature_names, rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\nTop feature importances (Random Forest):")
    for fname, imp in importances:
        print(f"  {fname:<20s} {imp:.4f}")

    # ── save summary ─────────────────────────────────────────────────────
    summary = {
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
        "feature_importances": {n: round(float(i), 4) for n, i in importances},
    }
    out_path = os.path.join(os.path.dirname(__file__), "evaluation_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation summary saved → {out_path}")


if __name__ == "__main__":
    main()