"""Generate a reference month and a drifted "current" month of loan applications.

Changes in the current data:
- income shifts down ~15%
- a new channel value "partner_api" appears
- age has some impossible values and more missing values
- the income/loan_amount relationship changes (an interaction a per-column test misses)
"""
from pathlib import Path

import numpy as np
import pandas as pd


def make(n: int, seed: int, drifted: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.8, 0.4, n) * (0.85 if drifted else 1.0)
    ratio = rng.normal(0.35 if not drifted else 0.5, 0.08, n).clip(0.05, None)
    loan = (income * ratio).round(-2)
    age = rng.integers(21, 70, n).astype(float)
    age[rng.random(n) < (0.08 if drifted else 0.01)] = np.nan
    if drifted:
        age[rng.choice(n, 15, replace=False)] = rng.choice([-1, 150], 15)
    channels = ["web", "branch", "phone"] + (["partner_api"] if drifted else [])
    probs = [0.5, 0.3, 0.2] if not drifted else [0.4, 0.25, 0.15, 0.2]
    return pd.DataFrame(
        {
            "application_id": [f"A{seed}{i:06d}" for i in range(n)],
            "age": age,
            "income": income.round(2),
            "loan_amount": loan,
            "channel": rng.choice(channels, n, p=probs),
            "employment_years": rng.gamma(2, 3, n).round(1),
        }
    )


if __name__ == "__main__":
    out = Path(__file__).parent
    make(5000, 1, drifted=False).to_csv(out / "reference.csv", index=False)
    make(5000, 2, drifted=True).to_csv(out / "current.csv", index=False)
    print(f"wrote {out / 'reference.csv'} and {out / 'current.csv'}")
