"""Seeded synthetic dataset generator for unit tests and CI only.

NEVER use generated data from this module for reported model metrics or UI claims.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_customers(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataframe matching the Kaggle Customer Personality schema.

    Contains 3 cleanly separated synthetic archetypes so clustering/stability/response
    tests run deterministically in CI without touching real data.
    """
    rng = np.random.default_rng(seed)
    n = int(n_rows)
    grp = rng.choice([0, 1, 2], size=n, p=[0.35, 0.35, 0.30])

    # Distinct synthetic distributions for income and spending
    income = np.where(
        grp == 0,
        rng.normal(76000, 9000, n),
        np.where(grp == 1, rng.normal(50000, 7000, n), rng.normal(28000, 6000, n)),
    ).clip(8000, 140000)

    wines = np.where(
        grp == 0,
        rng.normal(700, 150, n),
        np.where(grp == 1, rng.normal(240, 80, n), rng.normal(30, 20, n)),
    ).clip(0, 1500)
    meat = np.where(
        grp == 0,
        rng.normal(420, 100, n),
        np.where(grp == 1, rng.normal(130, 50, n), rng.normal(25, 15, n)),
    ).clip(0, 1200)
    fruits = np.where(
        grp == 0, rng.normal(65, 25, n), np.where(grp == 1, rng.normal(25, 12, n), rng.normal(5, 4, n))
    ).clip(0, 200)
    fish = np.where(
        grp == 0, rng.normal(80, 30, n), np.where(grp == 1, rng.normal(30, 14, n), rng.normal(6, 5, n))
    ).clip(0, 250)
    sweet = np.where(
        grp == 0, rng.normal(60, 25, n), np.where(grp == 1, rng.normal(22, 10, n), rng.normal(5, 4, n))
    ).clip(0, 200)
    gold = np.where(
        grp == 0, rng.normal(90, 30, n), np.where(grp == 1, rng.normal(45, 20, n), rng.normal(12, 8, n))
    ).clip(0, 300)

    kidhome = np.where(grp == 0, 0, np.where(grp == 1, rng.integers(0, 2, n), rng.integers(1, 3, n)))
    teenhome = np.where(grp == 0, rng.integers(0, 2, n), rng.integers(0, 2, n))

    base_date = pd.Timestamp("2012-08-01")
    offsets = rng.integers(0, 690, size=n)
    dt_customer = [(base_date + pd.Timedelta(days=int(d))).strftime("%d-%m-%Y") for d in offsets]

    response_prob = np.where(grp == 0, 0.28, np.where(grp == 1, 0.14, 0.06))
    response = rng.binomial(1, response_prob)

    return pd.DataFrame(
        {
            "ID": np.arange(1000, 1000 + n),
            "Year_Birth": rng.integers(1950, 1995, size=n),
            "Education": rng.choice(
                ["Graduation", "PhD", "Master", "2n Cycle", "Basic"],
                size=n,
                p=[0.50, 0.22, 0.16, 0.09, 0.03],
            ),
            "Marital_Status": rng.choice(
                ["Married", "Together", "Single", "Divorced", "Widow"],
                size=n,
                p=[0.39, 0.26, 0.21, 0.10, 0.04],
            ),
            "Income": np.round(income, 0),
            "Kidhome": kidhome.astype(int),
            "Teenhome": teenhome.astype(int),
            "Dt_Customer": dt_customer,
            "Recency": rng.integers(0, 100, size=n),
            "MntWines": np.round(wines, 0).astype(int),
            "MntFruits": np.round(fruits, 0).astype(int),
            "MntMeatProducts": np.round(meat, 0).astype(int),
            "MntFishProducts": np.round(fish, 0).astype(int),
            "MntSweetProducts": np.round(sweet, 0).astype(int),
            "MntGoldProds": np.round(gold, 0).astype(int),
            "NumDealsPurchases": np.where(
                grp == 0, rng.integers(0, 3, n), rng.integers(1, 7, n)
            ).astype(int),
            "NumWebPurchases": np.where(
                grp == 0, rng.integers(4, 11, n), rng.integers(1, 6, n)
            ).astype(int),
            "NumCatalogPurchases": np.where(
                grp == 0, rng.integers(3, 10, n), rng.integers(0, 4, n)
            ).astype(int),
            "NumStorePurchases": np.where(
                grp == 0, rng.integers(5, 13, n), rng.integers(2, 7, n)
            ).astype(int),
            "NumWebVisitsMonth": np.where(
                grp == 0, rng.integers(1, 5, n), rng.integers(4, 10, n)
            ).astype(int),
            "AcceptedCmp3": rng.binomial(1, np.where(grp == 0, 0.14, 0.05)),
            "AcceptedCmp4": rng.binomial(1, np.where(grp == 0, 0.14, 0.04)),
            "AcceptedCmp5": rng.binomial(1, np.where(grp == 0, 0.18, 0.02)),
            "AcceptedCmp1": rng.binomial(1, np.where(grp == 0, 0.16, 0.02)),
            "AcceptedCmp2": rng.binomial(1, np.where(grp == 0, 0.03, 0.01)),
            "Complain": rng.binomial(1, 0.01, size=n),
            "Z_CostContact": np.full(n, 3, dtype=int),
            "Z_Revenue": np.full(n, 11, dtype=int),
            "Response": response.astype(int),
        }
    )
