import pandas as pd
import numpy as np
from pathlib import Path
from scipy.optimize import minimize

# Load and aggregate daily revenue
data = pd.read_csv(
    "Data/Processed/causal_pricing_dataset.csv",
    parse_dates=["date"]
)

daily = data.groupby(
    ["date", "region"], as_index=False
)["revenue"].sum()

pivot = daily.pivot(
    index="date", columns="region", values="revenue"
).sort_index()

treatment_start = pd.Timestamp("2025-07-01")
pre_mask = pivot.index < treatment_start
post_mask = pivot.index >= treatment_start

treated_region = "Coimbatore"
regions = list(pivot.columns)

def fit_synthetic_control(target, donors, pre_mask):
    y = pivot.loc[pre_mask, target].to_numpy(dtype=float)
    X = pivot.loc[pre_mask, donors].to_numpy(dtype=float)

    # Scale values to improve optimization stability
    scale = max(np.mean(np.abs(y)), 1.0)
    y_scaled = y / scale
    X_scaled = X / scale

    n = len(donors)

    def objective(weights):
        residual = y_scaled - X_scaled @ weights
        return np.mean(residual ** 2)

    result = minimize(
        objective,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        ],
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(
            f"Optimization failed for {target}: {result.message}"
        )

    return result.x

results = []

# Test Coimbatore and each donor as a placebo-treated region
for target in regions:
    donors = [region for region in regions if region != target]

    weights = fit_synthetic_control(target, donors, pre_mask)

    actual = pivot[target].to_numpy(dtype=float)
    synthetic = pivot[donors].to_numpy(dtype=float) @ weights

    pre_errors = actual[pre_mask] - synthetic[pre_mask]
    post_errors = actual[post_mask] - synthetic[post_mask]

    pre_rmse = np.sqrt(np.mean(pre_errors ** 2))
    post_effect = np.mean(post_errors)
    post_actual_mean = np.mean(actual[post_mask])
    post_synthetic_mean = np.mean(synthetic[post_mask])

    # Ratio of post-treatment RMSPE to pre-treatment RMSPE
    pre_rmspe = np.sqrt(np.mean(pre_errors ** 2))
    post_rmspe = np.sqrt(np.mean(post_errors ** 2))
    rmspe_ratio = (
        post_rmspe / pre_rmspe if pre_rmspe > 0 else np.nan
    )

    results.append({
        "region": target,
        "pre_treatment_RMSE": pre_rmse,
        "post_actual_mean_revenue": post_actual_mean,
        "post_synthetic_mean_revenue": post_synthetic_mean,
        "average_post_effect": post_effect,
        "post_pre_RMSPE_ratio": rmspe_ratio
    })

results_df = pd.DataFrame(results).sort_values("region")

output_folder = Path("Data/Processed")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "placebo_test_results.csv"
results_df.to_csv(output_path, index=False)

print("\nPLACEBO TEST RESULTS")
print(results_df.round(2).to_string(index=False))
print(f"\nResults saved to: {output_path}")
print(
    "\nNote: This is a diagnostic using simulated data; "
    "results are not proof of a real-world causal effect."
)