"""Generate clearly synthetic demo data for both project tasks.

These rule-based labels are for testing the application only, not credit scoring.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
DATA_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
n = 2000

credit_score = np.clip(rng.normal(650, 70, n).astype(int), 300, 850)
property_price = np.clip(rng.normal(5_000_000, 1_500_000, n), 250_000, None).astype(int)
loan_requested = np.round(property_price * rng.uniform(0.1, 0.8, n)).astype(int)
num_defaults = rng.poisson(0.2, n)
income = np.clip(rng.normal(600_000, 200_000, n), 60_000, None).astype(int)
property_locations = rng.choice(["Urban", "Semi-Urban", "Rural"], n, p=[0.5, 0.3, 0.2])
applicant_locations = rng.choice(["CityA", "CityB", "CityC", "CityD"], n)

# Synthetic sanction target, bounded by property value.
raw_sanction = (
    0.2 * property_price
    + 0.32 * loan_requested
    + 0.5 * income
    + (credit_score - 600) * 1_000
    - num_defaults * 50_000
)
loan_sanction = np.clip(
    (raw_sanction * rng.uniform(0.85, 1.05, n)).astype(int),
    20_000,
    property_price,
)

# Illustrative rule-generated binary target. It is intentionally not a real
# lender policy and must never be interpreted as a real approval decision.
approval_score = (
    (credit_score >= 620)
    & (num_defaults <= 1)
    & (income >= 180_000)
    & ((loan_requested / property_price) <= 0.75)
)
# Add modest label noise so the demo is not perfectly deterministic.
flip = rng.random(n) < 0.06
approval_score = np.where(flip, ~approval_score, approval_score)
loan_status = np.where(approval_score, "Approved", "Rejected")

df = pd.DataFrame({
    "Credit_Score": credit_score,
    "Property_Price": property_price,
    "Loan_Amount_Requested": loan_requested,
    "Number_of_Defaults": num_defaults,
    "Income": income,
    "Property_Location": property_locations,
    "Applicant_Location": applicant_locations,
    "Loan_Sanction_Amount": loan_sanction,
    "Loan_Status": loan_status,
})
path = DATA_DIR / "loan_data.csv"
df.to_csv(path, index=False)
print(f"Saved {len(df)} synthetic demo rows to {path}")
print("Loan_Status distribution (synthetic):")
print(df["Loan_Status"].value_counts().to_string())
