import pandas as pd

# Load causal dataset
data = pd.read_csv("Data/Processed/causal_pricing_dataset.csv")

# Convert date column
data["date"] = pd.to_datetime(data["date"])

print("=== CAUSAL DATASET VALIDATION ===")

# 1. Dataset shape
print("\n1. Dataset shape:")
print(data.shape)

# 2. Date coverage
print("\n2. Date coverage:")
print("Start date:", data["date"].min().date())
print("End date:", data["date"].max().date())

# 3. Missing values
print("\n3. Missing values:")
print(data.isnull().sum())

# 4. Duplicate rows
print("\n4. Duplicate rows:")
print(data.duplicated().sum())

# 5. Regions
print("\n5. Regions:")
print(sorted(data["region"].unique()))

# 6. Treatment assignment
print("\n6. Treatment assignment:")
print(data.groupby("region")["treated"].sum())

# 7. Treatment period
print("\n7. Treatment period:")
print(data.groupby("region")["treatment_period"].sum())

# 8. Pre-treatment observations
print("\n8. Pre-treatment observations:")
print(data.groupby("region")["pre_treatment"].sum())

# 9. Products
print("\n9. Products:")
print(sorted(data["product"].unique()))

# 10. Final validation
if (
    data.isnull().sum().sum() == 0
    and data.duplicated().sum() == 0
    and data["treatment_period"].sum() == 736
):
    print("\n✅ CAUSAL DATASET VALIDATION PASSED")
else:
    print("\n❌ CAUSAL DATASET VALIDATION FAILED")