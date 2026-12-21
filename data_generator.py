"""
data_generator.py
=================
Generates a realistic synthetic telecom customer churn dataset.

Columns produced
----------------
tenure              : int   – months the customer has been with the company (1-72)
monthly_charges     : float – current monthly bill ($)
total_charges       : float – cumulative amount billed
contract_type       : str   – Month-to-month | One year | Two year
tech_support        : str   – Yes | No | No internet service
paperless_billing   : str   – Yes | No
churn               : int   – 1 = churned, 0 = retained (target)
"""

import numpy as np
import pandas as pd


def generate_churn_dataset(
    n_customers: int = 5_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Build a synthetic telecom churn dataset whose feature-importance patterns
    mirror real-world subscriber behaviour.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(random_state)

    # ── tenure ────────────────────────────────────────────────────────────
    tenure = rng.integers(1, 73, size=n_customers)

    # ── charges ──────────────────────────────────────────────────────────
    monthly_charges = np.round(
        rng.normal(loc=65, scale=25, size=n_customers).clip(20, 120), 2
    )
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 10, n_customers), 2)
    total_charges = np.where(total_charges < 0, 0.0, total_charges)

    # ── categoricals ──────────────────────────────────────────────────────
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.25, 0.20],
    )
    tech_support = rng.choice(
        ["Yes", "No", "No internet service"],
        size=n_customers,
        p=[0.40, 0.35, 0.25],
    )
    paperless_billing = rng.choice(
        ["Yes", "No"], size=n_customers, p=[0.45, 0.55]
    )

    # ── churn logic (logistic link so probabilities stay in [0, 1]) ────────
    logit = (
        -2.5                          # intercept
        + 0.045 * tenure * -1         # longer tenure  → lower churn
        + 0.025 * monthly_charges     # higher charges → higher churn
        + np.where(contract_type == "Month-to-month", 1.6, 0)
        + np.where(contract_type == "One year", 0.4, 0)
        + np.where(tech_support == "Yes", -0.7, 0)
        + np.where(paperless_billing == "Yes", 0.5, 0)
        + rng.normal(0, 0.6, n_customers)   # noise
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "churn": churn,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_churn_dataset()
    out = "/mnt/data/customer-churn-analysis/src/churn_data.csv"
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} rows → {out}")
    print(df.head())
    print(f"\nChurn rate: {df['churn'].mean():.2%}")