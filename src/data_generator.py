"""Synthetic telecom customer churn dataset generator.

Generates realistic customer churn tabular data with numeric and categorical
features for classification modeling demonstrations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_data(n_samples: int = 1200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    customer_id = [f"CUST-{1000 + i}" for i in range(n_samples)]
    tenure_months = rng.integers(1, 72, size=n_samples)
    monthly_charges = np.round(rng.uniform(20.0, 115.0, size=n_samples), 2)
    contract_types = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_samples,
        p=[0.40, 0.45, 0.15],
    )
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.20, 0.25, 0.20],
    )
    total_charges = np.round(
        monthly_charges * tenure_months * rng.uniform(0.92, 1.05, size=n_samples),
        2,
    )

    linear_comb = (
        0.035 * (monthly_charges - 65.0)
        - 0.045 * (tenure_months - 30.0)
        + (contract_types == "Month-to-month") * 0.95
        - (contract_types == "Two year") * 1.10
        + (internet_service == "Fiber optic") * 0.45
        - (tech_support == "Yes") * 0.50
        + (payment_method == "Electronic check") * 0.35
        - 0.40
    )
    churn_prob = 1.0 / (1.0 + np.exp(-linear_comb))
    churn = (rng.uniform(size=n_samples) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_types,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "payment_method": payment_method,
            "churn": churn,
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic churn dataset.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/customer_churn.csv",
        help="Path where the CSV file will be written.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1200,
        help="Number of synthetic rows to produce.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_churn_data(n_samples=args.samples, random_state=args.seed)
    df.to_csv(out_path, index=False)
    churn_rate = df["churn"].mean() * 100
    print(f"Generated {len(df)} records -> {out_path} (churn rate: {churn_rate:.1f}%)")


if __name__ == "__main__":
    main()
