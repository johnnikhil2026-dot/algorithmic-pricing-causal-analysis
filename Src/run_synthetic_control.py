import pandas as pd
import numpy as np
from scipy.optimize import minimize, nnls

# Load dataset
data = pd.read_csv("Data/Processed/causal_pricing_dataset.csv")
data["date"] = pd.to_datetime(data["date"])

# Define treatment settings
treated_region = "Coimbatore"
treatment_start = pd.Timestamp("2025-07-01")

# Aggregate product-level revenue into daily regional revenue
daily_revenue = (
    data.groupby(["date", "region"], as_index=False)["revenue"]
    .sum()
)

# Create date-by-region revenue matrix
revenue_matrix = daily_revenue.pivot(
    index="date",
    columns="region",
    values="revenue"
).sort_index()

# Separate pre-treatment period
pre_data = revenue_matrix[revenue_matrix.index < treatment_start]

# Treated region's pre-treatment revenue
treated_pre = pre_data[treated_region].to_numpy()

# Donor regions: every region except Coimbatore
donor_regions = [
    region for region in revenue_matrix.columns
    if region != treated_region
]
donor_pre = pre_data[donor_regions].to_numpy()
# Minimize pre-treatment prediction error using stable SLSQP optimization
def objective(weights):
    synthetic_revenue = donor_pre @ weights
    return np.mean((treated_pre - synthetic_revenue) ** 2)

# Scale revenue values to improve numerical stability
scale = np.mean(treated_pre)
treated_scaled = treated_pre / scale
donor_scaled = donor_pre / scale

def scaled_objective(weights):
    synthetic_revenue = donor_scaled @ weights
    return np.mean((treated_scaled - synthetic_revenue) ** 2)

initial_weights = np.ones(len(donor_regions)) / len(donor_regions)

result = minimize(
    scaled_objective,
    initial_weights,
    method="SLSQP",
    bounds=[(0, 1)] * len(donor_regions),
    constraints=[
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
    ],
    options={"maxiter": 5000, "ftol": 1e-10}
)

if not result.success:
    print("SLSQP warning:", result.message)
    print("Trying alternative initialization...")

    # Try several starting points and keep the best successful fit
    candidates = []

    for start in [
        np.ones(len(donor_regions)) / len(donor_regions),
        np.eye(len(donor_regions))[0],
        np.eye(len(donor_regions))[-1],
    ]:
        trial = minimize(
            scaled_objective,
            start,
            method="SLSQP",
            bounds=[(0, 1)] * len(donor_regions),
            constraints=[
                {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
            ],
            options={"maxiter": 5000, "ftol": 1e-10}
        )
        if trial.success:
            candidates.append(trial)

    if not candidates:
        raise RuntimeError(
            "Optimization still failed. Please share the full error output."
        )

    result = min(candidates, key=lambda trial: trial.fun)

weights = result.x
result.fun = np.mean((treated_pre - donor_pre @ weights) ** 2)
print("=== SYNTHETIC CONTROL RESULTS ===")
print("\nDonor region weights:")
for region, weight in zip(donor_regions, weights):
    print(f"{region:12s}: {weight:.4f} ({weight * 100:.2f}%)")

print(f"\nTotal weight: {weights.sum():.6f}")
print(f"Pre-treatment MSPE: {result.fun:.2f}")

# Save donor weights for later analysis
weights_df = pd.DataFrame({
    "region": donor_regions,
    "weight": weights
}).sort_values("weight", ascending=False)

weights_df.to_csv(
    "Data/Processed/synthetic_control_weights.csv",
    index=False
)

# Build actual vs synthetic revenue series
synthetic_revenue = revenue_matrix[donor_regions].to_numpy() @ weights

comparison = pd.DataFrame({
    "date": revenue_matrix.index,
    "actual_coimbatore_revenue": revenue_matrix[treated_region].to_numpy(),
    "synthetic_coimbatore_revenue": synthetic_revenue
})

comparison["period"] = np.where(
    comparison["date"] < treatment_start,
    "pre-treatment",
    "post-treatment"
)

comparison.to_csv(
    "Data/Processed/synthetic_control_comparison.csv",
    index=False
)

print("\nSaved donor weights:")
print("Data/Processed/synthetic_control_weights.csv")
print("\nSaved actual vs synthetic comparison:")
print("Data/Processed/synthetic_control_comparison.csv")
print("\nSynthetic Control model completed successfully.")