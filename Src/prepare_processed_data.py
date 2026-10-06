import pandas as pd

# Load raw datasets
transactions = pd.read_csv(
    "Data/Raw/regional_transactions.csv"
)

competitor = pd.read_csv(
    "Data/Raw/competitor_pricing.csv"
)

# Convert date columns to datetime
transactions["date"] = pd.to_datetime(transactions["date"])
competitor["date"] = pd.to_datetime(competitor["date"])

# Merge using common keys
df = transactions.merge(
    competitor,
    on=["date", "region", "product"],
    how="left"
)

# Sort for easier analysis
df = df.sort_values(
    ["date", "region", "product"]
).reset_index(drop=True)

# Basic validation
assert len(df) == len(transactions), (
    "Unexpected row count after merge"
)

assert df["competitor_price"].notna().all(), (
    "Missing competitor prices found"
)

# Save processed dataset
output_path = "Data/Processed/causal_pricing_dataset.csv"

df.to_csv(
    output_path,
    index=False
)

print("Processed dataset created successfully!")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Saved to: {output_path}")

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())