import pandas as pd

# Load processed causal dataset
data = pd.read_csv("Data/Processed/causal_pricing_dataset.csv")

# Convert date column to datetime
data["date"] = pd.to_datetime(data["date"])

# Define treatment region and treatment start date
treatment_region = "Coimbatore"
treatment_start = pd.Timestamp("2025-07-01")

# Create treatment-period indicator
data["treatment_period"] = (
    (data["region"] == treatment_region)
    & (data["date"] >= treatment_start)
).astype(int)

# Create pre-treatment learning-period indicator
data["pre_treatment"] = (
    data["date"] < treatment_start
).astype(int)

# Save updated dataset
output_path = "Data/Processed/causal_pricing_dataset.csv"
data.to_csv(output_path, index=False)

# Validation
print("Treatment period preparation completed successfully.")

print("\nTreatment region:")
print(treatment_region)

print("\nTreatment start date:")
print(treatment_start.date())

print("\nTreatment period rows:")
print(data["treatment_period"].sum())

print("\nPre-treatment rows:")
print(data["pre_treatment"].sum())

print("\nTreatment rows by region:")
print(
    data.groupby("region")["treatment_period"]
    .sum()
    .sort_values(ascending=False)
)

print("\nDataset shape:")
print(data.shape)