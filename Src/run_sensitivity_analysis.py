
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import minimize

# Load processed dataset
data = pd.read_csv(
    "Data/Processed/causal_pricing_dataset.csv",
    parse_dates=["date"]
)

# Aggregate daily regional revenue
daily = data.groupby(
    ["date", "region"], as_index=False
)["revenue"].sum()

pivot = daily.pivot(
    index="date",
    columns="region",
    values="revenue"
).sort_index()

# Treatment settings
treated_region = "Coimbatore"
treatment_start = pd.Timestamp("2025-07-01")

pre_mask = pivot.index < treatment_start
post_mask = pivot.index >= treatment_start

donor_regions = [
    region for region in pivot.columns
    if region != treated_region
]

def fit_synthetic_control(target, donors):
    y = pivot.loc[pre_mask, target].to_numpy(dtype=float)
    X = pivot.loc[pre_mask, donors].to_numpy(dtype=float)

    scale = max(np.mean(np.abs(y)), 1.0)
    y_scaled = y / scale
    X_scaled = X / scale

    n = len(donors)

    def objective(weights):
        return np.mean((y_scaled - X_scaled @ weights) ** 2)

    result = minimize(
        objective,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        ],
        options={"maxiter": 5000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x

# Baseline and leave-one-donor-out tests
scenarios = [("Baseline", None)]

for region in donor_regions:
    scenarios.append((f"Without_{region}", region))

results = []

for scenario, removed_region in scenarios:

    current_donors = [
        region for region in donor_regions
        if region != removed_region
    ]

    weights = fit_synthetic_control(
        treated_region,
        current_donors
    )

    actual = pivot[treated_region].to_numpy(dtype=float)

    synthetic = (
        pivot[current_donors].to_numpy(dtype=float) @ weights
    )

    pre_errors = actual[pre_mask] - synthetic[pre_mask]
    post_errors = actual[post_mask] - synthetic[post_mask]

    pre_rmse = np.sqrt(np.mean(pre_errors ** 2))
    post_rmse = np.sqrt(np.mean(post_errors ** 2))

    post_effect = np.mean(post_errors)

    rmspe_ratio = (
        post_rmse / pre_rmse if pre_rmse > 0 else np.nan
    )

    results.append({
        "scenario": scenario,
        "removed_donor": removed_region or "None",
        "donor_count": len(current_donors),
        "pre_treatment_RMSE": pre_rmse,
        "post_treatment_RMSE": post_rmse,
        "average_post_effect": post_effect,
        "post_pre_RMSPE_ratio": rmspe_ratio
    })

# Save results separately
results_df = pd.DataFrame(results)

output_path = Path(
    "Data/Processed/sensitivity_analysis_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\n=== DONOR SENSITIVITY ANALYSIS ===")
print(results_df.round(2).to_string(index=False))

print(f"\nResults saved to: {output_path}")
print("\nSensitivity analysis completed.")
print(
    "\nNote: Results use simulated data and are "
    "diagnostic, not proof of causal impact."
)
