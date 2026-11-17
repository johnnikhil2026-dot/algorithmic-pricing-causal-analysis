from pathlib import Path

import pandas as pd
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

st.set_page_config(
    page_title="Algorithmic Pricing Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("Algorithmic Pricing – Causal Analysis Engine")
st.caption("Interactive dashboard | Exploratory analysis on simulated data")

st.warning(
    "Disclaimer: This project uses simulated data. "
    "The estimates are exploratory and do not prove real-world causal effects."
)

# Load datasets
@st.cache_data
def load_data():
    comparison = pd.read_csv(
        DATA_DIR / "synthetic_control_comparison.csv"
    )
    placebo = pd.read_csv(
        DATA_DIR / "placebo_test_results.csv"
    )
    dml = pd.read_csv(
        DATA_DIR / "dml_analysis_results.csv"
    )
    return comparison, placebo, dml


try:
    comparison, placebo, dml = load_data()

    # Revenue metrics
    actual_revenue = comparison["actual_coimbatore_revenue"].sum()
    synthetic_revenue = comparison["synthetic_coimbatore_revenue"].sum()
    revenue_difference = actual_revenue - synthetic_revenue

    st.header("1. Causal Impact Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Actual Revenue", f"{actual_revenue:,.0f}")
    col2.metric("Synthetic Revenue", f"{synthetic_revenue:,.0f}")
    col3.metric(
        "Revenue Difference",
        f"{revenue_difference:,.0f}",
        delta=f"{revenue_difference:,.0f}"
    )

    st.subheader("Actual vs Synthetic Revenue")

    chart_data = comparison.copy()
    chart_data["date"] = pd.to_datetime(chart_data["date"])
    chart_data = chart_data.set_index("date")

    st.line_chart(
        chart_data[
            [
                "actual_coimbatore_revenue",
                "synthetic_coimbatore_revenue"
            ]
        ]
    )

    # Placebo analysis
    st.header("2. Placebo Test & Model Validation")
   st.dataframe(placebo, width="stretch")

    # DML results
    st.header("3. Double Machine Learning")

    result = dml.iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Estimated Treatment Effect",
        f"{result['ate_estimate']:,.2f}"
    )
    col2.metric(
        "95% CI Lower",
        f"{result['ci_lower_95']:,.2f}"
    )
    col3.metric(
        "95% CI Upper",
        f"{result['ci_upper_95']:,.2f}"
    )

    st.caption(
        "DML estimates are exploratory. "
        "Interpret them cautiously because treatment assignment "
        "and available controls may limit causal identification."
    )

    st.success("Dashboard data loaded successfully.")

except FileNotFoundError as error:
    st.error(f"Required dataset not found: {error}")

except Exception as error:
    st.error(f"Dashboard error: {error}")