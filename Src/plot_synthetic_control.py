import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load actual vs synthetic revenue data
input_path = Path("Data/Processed/synthetic_control_comparison.csv")
data = pd.read_csv(input_path, parse_dates=["date"])

# Sort data by date
data = data.sort_values("date")

# Create output folder if needed
output_folder = Path("Reports")
output_folder.mkdir(parents=True, exist_ok=True)

# Create revenue comparison graph
plt.figure(figsize=(14, 7))

plt.plot(
    data["date"],
    data["actual_coimbatore_revenue"],
    label="Actual Coimbatore Revenue",
    linewidth=2
)

plt.plot(
    data["date"],
    data["synthetic_coimbatore_revenue"],
    label="Synthetic Coimbatore Revenue",
    linewidth=2
)

# Mark the treatment start date
treatment_start = pd.Timestamp("2025-07-01")
plt.axvline(
    treatment_start,
    linestyle="--",
    linewidth=2,
    label="Treatment Start (1 July 2025)"
)

plt.title(
    "Actual vs Synthetic Coimbatore Revenue",
    fontsize=16
)
plt.xlabel("Date")
plt.ylabel("Daily Revenue")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save graph
output_path = output_folder / "actual_vs_synthetic_revenue.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("Revenue comparison graph created successfully!")
print(f"Graph saved to: {output_path}")
print(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")
print(f"Total observations: {len(data)}")