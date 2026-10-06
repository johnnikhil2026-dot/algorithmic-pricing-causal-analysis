import pandas as pd
from dowhy import CausalModel

# Load processed dataset
data = pd.read_csv("Data/Processed/causal_pricing_dataset.csv")

# Create causal model
model = CausalModel(
    data=data,
    treatment="treated",
    outcome="revenue",
    common_causes=[
        "price",
        "promotion",
        "competitor_price",
        "competitor_promotion",
        "competitor_discount",
    ],
)

# Display causal graph
model.view_model()

print("Causal DAG created successfully.")
print("\nTreatment variable: treated")
print("Outcome variable: revenue")
print("\nCommon causes:")
print([
    "price",
    "promotion",
    "competitor_price",
    "competitor_promotion",
    "competitor_discount",
])