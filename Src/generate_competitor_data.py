import pandas as pd
import numpy as np

# Reproducible results
np.random.seed(42)

# Project settings
regions = [
    "Chennai",
    "Coimbatore",
    "Madurai",
    "Salem",
    "Trichy",
    "Erode",
    "Tirunelveli",
    "Vellore"
]

products = [
    "Product_A",
    "Product_B",
    "Product_C",
    "Product_D"
]

dates = pd.date_range(
    start="2025-01-01",
    end="2025-12-31",
    freq="D"
)

rows = []

# Base competitor prices
base_prices = {
    "Product_A": 98,
    "Product_B": 148,
    "Product_C": 198,
    "Product_D": 248
}

# Generate competitor pricing telemetry
for date in dates:
    for region in regions:
        for product in products:

            base_price = base_prices[product]

            # Regional price variation
            regional_effect = {
                "Chennai": 1.03,
                "Coimbatore": 1.00,
                "Madurai": 0.98,
                "Salem": 0.97,
                "Trichy": 0.99,
                "Erode": 0.96,
                "Tirunelveli": 0.95,
                "Vellore": 1.01
            }

            competitor_price = (
                base_price
                * regional_effect[region]
                * np.random.normal(1.0, 0.025)
            )

            # Competitor promotion
            competitor_promotion = np.random.binomial(1, 0.18)

            # Discount depends on promotion
            if competitor_promotion == 1:
                competitor_discount = np.random.uniform(5, 20)
            else:
                competitor_discount = 0.0

            # Apply competitor discount to observed price
            competitor_price *= (
                1 - competitor_discount / 100
            )

            rows.append([
                date,
                region,
                product,
                round(competitor_price, 2),
                competitor_promotion,
                round(competitor_discount, 2)
            ])

# Create DataFrame
df = pd.DataFrame(
    rows,
    columns=[
        "date",
        "region",
        "product",
        "competitor_price",
        "competitor_promotion",
        "competitor_discount"
    ]
)

# Save raw competitor telemetry
output_path = "Data/Raw/competitor_pricing.csv"
df.to_csv(output_path, index=False)

print("Competitor pricing dataset created successfully!")
print(f"Rows: {len(df):,}")
print(f"Saved to: {output_path}")

print("\nFirst 5 rows:")
print(df.head())