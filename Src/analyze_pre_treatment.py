
import pandas as pd

# Load the processed causal dataset
data = pd.read_csv("Data/Processed/causal_pricing_dataset.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

# Keep only the pre-treatment period
pre_data = data[data["pre_treatment"] == 1].copy()

# Calculate daily revenue for each region
daily_revenue = (
    pre_data.groupby(["date", "region"], as_index=False)["revenue"]
    .sum()
)

# Calculate average daily revenue by region
region_summary = (
    daily_revenue.groupby("region")["revenue"]
    .agg(["mean", "std", "min", "max"])
    .round(2)
    .sort_values("mean", ascending=False)
)

print("=== PRE-TREATMENT REVENUE ANALYSIS ===")

print("\nPre-treatment date range:")
print(pre_data["date"].min().date(), "to", pre_data["date"].max().date())

print("\nDaily revenue summary by region:")
print(region_summary)

# Save results for later analysis
output_path = "Data/Processed/pre_treatment_revenue_summary.csv"
region_summary.to_csv(output_path)

print("\nDaily observations per region:")
print(daily_revenue.groupby("region").size())

print(f"\nSummary saved to: {output_path}")
print("\nPre-treatment analysis completed successfully.")
