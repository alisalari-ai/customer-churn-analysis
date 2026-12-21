"""Model training pipeline for customer churn classification.

Trains Logistic Regression and Random Forest models on synthetic customer churn data,
evaluates performance metrics, and logs classification reports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.data_generator import generate_churn_data
except ModuleNotFoundError:
    from data_generator import generate_churn_data


NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL_FEATURES = ["contract_type", "internet_service", "tech_support", "payment_method"]
TARGET = "churn"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(np.round(accuracy_score(y_true, y_pred), 4)),
        "precision": float(np.round(precision_score(y_true, y_pred, zero_division=0), 4)),
        "recall": float(np.round(recall_score(y_true, y_pred, zero_division=0), 4)),
        "f1": float(np.round(f1_score(y_true, y_pred, zero_division=0), 4)),
        "roc_auc": float(np.round(roc_auc_score(y_true, y_proba), 4)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer churn models.")
    parser.add_argument("--samples", type=int, default=1500, help="Number of churn records.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for split and models.")
    parser.add_argument("--output-metrics", type=str, default="src/evaluation_summary.json")
    args = parser.parse_args()

    df = generate_churn_data(n_samples=args.samples, random_state=args.seed)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=args.seed, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=args.seed)),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150, max_depth=6, random_state=args.seed
                    ),
                ),
            ]
        ),
    }

    results: Dict[str, Any] = {}
    print(f"Dataset: {len(df)} samples | Features: {X.shape[1]}")
    print("=" * 60)

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        results[name] = metrics

        print(f"Model: {name}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"F1-Score:  {metrics['f1']:.4f}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print("-" * 60)
        print(classification_report(y_test, y_pred, digits=4))
        print("=" * 60)

    out_metrics_path = Path(args.output_metrics)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved evaluation metrics to {out_metrics_path}")


if __name__ == "__main__":
    main()
