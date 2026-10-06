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

# Generate regional transaction data
for date in dates:
    for region in regions:
        for product in products:

            # Base price by product
            base_prices = {
                "Product_A": 100,
                "Product_B": 150,
                "Product_C": 200,
                "Product_D": 250
            }

            price = base_prices[product] + np.random.normal(0, 5)

            # Promotion
            promotion = np.random.binomial(1, 0.20)

            # Treatment: Coimbatore pricing intervention starts July 1
            treated = int(
                region == "Coimbatore"
                and date >= pd.Timestamp("2025-07-01")
            )

            # Treatment changes the price
            if treated:
                price *= 0.90

            # Base demand
            base_demand = {
                "Product_A": 45,
                "Product_B": 35,
                "Product_C": 25,
                "Product_D": 20
            }

            units = base_demand[product]

            # Regional variation
            regional_effect = {
                "Chennai": 1.20,
                "Coimbatore": 1.10,
                "Madurai": 0.95,
                "Salem": 0.90,
                "Trichy": 0.85,
                "Erode": 0.80,
                "Tirunelveli": 0.75,
                "Vellore": 0.88
            }

            units *= regional_effect[region]

            # Promotion increases demand
            if promotion == 1:
                units *= 1.15

            # Treatment increases demand
            if treated:
                units *= 1.12

            # Random demand variation
            units *= np.random.normal(1.0, 0.10)

            units_sold = max(1, int(round(units)))

            # Revenue
            revenue = units_sold * price

            rows.append([
                date,
                region,
                product,
                units_sold,
                round(price, 2),
                round(revenue, 2),
                promotion,
                treated
            ])

# Create DataFrame
df = pd.DataFrame(
    rows,
    columns=[
        "date",
        "region",
        "product",
        "units_sold",
        "price",
        "revenue",
        "promotion",
        "treated"
    ]
)

# Save raw dataset
output_path = "Data/Raw/regional_transactions.csv"
df.to_csv(output_path, index=False)

print("Transaction dataset created successfully!")
print(f"Rows: {len(df):,}")
print(f"Saved to: {output_path}")
print("\nFirst 5 rows:")
print(df.head())