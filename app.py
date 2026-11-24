
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Algorithmic Pricing | Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

# --------------------------------------------------
# PROFESSIONAL DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #f1f5f9 !important;
    }

    p, label {
        color: #cbd5e1;
    }

    div[data-testid="stMetric"] {
        background-color: #172338;
        border: 1px solid #293b55;
        padding: 20px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8;
    }

    div[data-testid="stMetricValue"] {
        color: #38bdf8;
    }

    .dashboard-subtitle {
        color: #94a3b8;
        font-size: 15px;
    }

    .info-card {
        background-color: #172338;
        border: 1px solid #293b55;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 15px;
    }

    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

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

    comparison["date"] = pd.to_datetime(
        comparison["date"]
    )

    return comparison, placebo, dml


# Find columns safely when CSV headings differ
def find_column(df, keywords):

    for column in df.columns:
        name = column.lower()

        if all(word in name for word in keywords):
            return column

    return None


# --------------------------------------------------
# LOAD APPLICATION DATA
# --------------------------------------------------

try:

    comparison, placebo, dml = load_data()

except FileNotFoundError as error:

    st.error(f"Required dataset not found: {error}")
    st.stop()

except Exception as error:

    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("📊 Pricing Analytics")

st.sidebar.caption("Causal Analysis Engine")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Causal Impact",
        "Placebo Validation",
        "DML Analysis"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption("PROJECT INFORMATION")
st.sidebar.write("Project: Algorithmic Pricing")
st.sidebar.write("Method: Causal Inference")
st.sidebar.write("Data: Simulated 2025 dataset")

st.sidebar.markdown("---")

st.sidebar.warning(
    "Research prototype. Results are exploratory, "
    "not proof of real-world causal effects."
)


# --------------------------------------------------
# COMMON FILTERS
# --------------------------------------------------

start_date = comparison["date"].min().date()
end_date = comparison["date"].max().date()

st.sidebar.subheader("Date Filter")

selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(start_date, end_date),
    min_value=start_date,
    max_value=end_date
)

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:

    filtered = comparison[
        (comparison["date"].dt.date >= selected_dates[0])
        & (comparison["date"].dt.date <= selected_dates[1])
    ].copy()

else:
    filtered = comparison.copy()


ACTUAL = "actual_coimbatore_revenue"
SYNTHETIC = "synthetic_coimbatore_revenue"

actual_revenue = filtered[ACTUAL].sum()
synthetic_revenue = filtered[SYNTHETIC].sum()
revenue_difference = actual_revenue - synthetic_revenue


# --------------------------------------------------
# COMMON HEADER
# --------------------------------------------------

st.title("Algorithmic Pricing Analytics")

st.markdown(
    '<p class="dashboard-subtitle">'
    'Causal Analysis Engine | Revenue Intelligence & Model Validation'
    '</p>',
    unsafe_allow_html=True
)

st.markdown("---")


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.subheader("Executive Overview")

    st.caption(
        "High-level summary of the Coimbatore pricing intervention."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Actual Revenue",
        f"{actual_revenue:,.0f}"
    )

    col2.metric(
        "Synthetic Revenue",
        f"{synthetic_revenue:,.0f}"
    )

    col3.metric(
        "Revenue Difference",
        f"{revenue_difference:,.0f}"
    )

    col4.metric(
        "Observations",
        f"{len(filtered):,}"
    )

    st.markdown("---")

    st.subheader("Revenue Performance")

    chart_data = filtered.sort_values("date")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=chart_data["date"],
        y=chart_data[ACTUAL],
        name="Actual Revenue",
        mode="lines",
        line=dict(color="#38bdf8", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=chart_data["date"],
        y=chart_data[SYNTHETIC],
        name="Synthetic Revenue",
        mode="lines",
        line=dict(color="#a78bfa", width=3, dash="dash")
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        height=430,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=20, r=20, t=40, b=20)
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    st.subheader("Project Summary")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="info-card">
        <h4>Analysis Methods</h4>
        <p>• Synthetic Control Method</p>
        <p>• Placebo Validation</p>
        <p>• Double Machine Learning</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="info-card">
        <h4>Research Objective</h4>
        <p>Evaluate the relationship between pricing
        interventions and revenue outcomes.</p>
        <p>Compare observed revenue against a
        synthetic control benchmark.</p>
        </div>
        """, unsafe_allow_html=True)


# --------------------------------------------------
# PAGE 2: CAUSAL IMPACT
# --------------------------------------------------

elif page == "Causal Impact":

    st.subheader("Causal Impact Analysis")

    st.caption(
        "Actual versus synthetic revenue comparison."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual Revenue",
        f"{actual_revenue:,.0f}"
    )

    col2.metric(
        "Synthetic Revenue",
        f"{synthetic_revenue:,.0f}"
    )

    col3.metric(
        "Revenue Difference",
        f"{revenue_difference:,.0f}"
    )

    st.markdown("---")

    st.subheader("Actual vs Synthetic Revenue Trend")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=filtered["date"],
        y=filtered[ACTUAL],
        name="Actual",
        line=dict(color="#38bdf8", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=filtered["date"],
        y=filtered[SYNTHETIC],
        name="Synthetic",
        line=dict(color="#a78bfa", width=3)
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        height=450,
        hovermode="x unified"
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    st.subheader("Monthly Revenue Comparison")

    monthly = filtered.copy()

    monthly["month"] = (
        monthly["date"].dt.to_period("M").astype(str)
    )

    monthly_summary = monthly.groupby("month")[
        [ACTUAL, SYNTHETIC]
    ].sum().reset_index()

    monthly_long = monthly_summary.melt(
        id_vars="month",
        var_name="Revenue Type",
        value_name="Revenue"
    )

    monthly_long["Revenue Type"] = (
        monthly_long["Revenue Type"].replace({
            ACTUAL: "Actual Revenue",
            SYNTHETIC: "Synthetic Revenue"
        })
    )

    fig_month = px.bar(
        monthly_long,
        x="month",
        y="Revenue",
        color="Revenue Type",
        barmode="group",
        color_discrete_sequence=["#38bdf8", "#a78bfa"]
    )

    fig_month.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        height=400
    )

    st.plotly_chart(fig_month, width="stretch")


# --------------------------------------------------
# PAGE 3: PLACEBO VALIDATION
# --------------------------------------------------

elif page == "Placebo Validation":

    st.subheader("Placebo Test & Model Validation")

    st.caption(
        "Comparison of placebo regions against the treated region."
    )

    region_col = find_column(placebo, ["region"])
    effect_col = find_column(placebo, ["effect"])
    rmspe_col = find_column(placebo, ["rmspe"])
    rmse_col = find_column(placebo, ["rmse"])
    col1, col2 = st.columns(2)

    if rmse_col:
        col1.metric(
            "Average Pre-treatment RMSE (8 Regions)",
            f"{placebo[rmse_col].mean():,.2f}"
        )

    if rmspe_col:
        col2.metric(
            "Average RMSPE Ratio (8 Regions)",
            f"{placebo[rmspe_col].mean():,.2f}"
        )

    st.markdown("---")

    if region_col and effect_col:

        st.subheader("Average Post-Treatment Effect by Region")

        fig_effect = px.bar(
            placebo,
            x=region_col,
            y=effect_col,
            color=region_col,
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        fig_effect.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111827",
            showlegend=False,
            height=400
        )

        st.plotly_chart(fig_effect, width="stretch")

    if region_col and rmspe_col:

        st.subheader("RMSPE Ratio by Region")

        fig_rmspe = px.bar(
            placebo,
            x=region_col,
            y=rmspe_col,
            color=region_col,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )

        fig_rmspe.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111827",
            showlegend=False,
            height=400
        )

        st.plotly_chart(fig_rmspe, width="stretch")

    st.markdown("---")

    st.markdown("---")

    st.subheader("Donor Sensitivity Analysis")

    sensitivity_path = DATA_DIR / "sensitivity_analysis_results.csv"

    if sensitivity_path.exists():

        sensitivity = pd.read_csv(sensitivity_path)

        st.caption(
            "Evaluates how removing individual donor regions "
            "changes the synthetic control estimate."
        )

        st.dataframe(
            sensitivity,
            width="stretch",
            hide_index=True
        )

        fig_sensitivity = px.bar(
            sensitivity,
            x="scenario",
            y="average_post_effect",
            color="scenario",
            title="Post-Treatment Effect Across Donor Scenarios"
        )

        fig_sensitivity.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111827",
            showlegend=False,
            height=450,
            xaxis_title="Donor Scenario",
            yaxis_title="Average Post-Treatment Effect"
        )

        st.plotly_chart(
            fig_sensitivity,
            width="stretch"
        )

        st.info(
            "Interpretation: Removing Chennai substantially changes "
            "the estimated effect, indicating donor sensitivity. "
            "The result should be interpreted cautiously."
        )

    else:
        st.warning("Sensitivity analysis results file not found.")


    st.subheader("Placebo Results Dataset")

    st.dataframe(
        placebo,
        width="stretch",
        hide_index=True
    )

    st.info(
        "Interpretation: Placebo tests help assess whether the "
        "observed pattern is unusual relative to comparison regions. "
        "They do not independently establish causality."
    )


# --------------------------------------------------
# PAGE 4: DOUBLE MACHINE LEARNING
# --------------------------------------------------

elif page == "DML Analysis":

    st.subheader("Double Machine Learning Analysis")

    st.caption(
        "Exploratory treatment-effect estimation using LinearDML."
    )

    result = dml.iloc[0]

    ate = result["ate_estimate"]
    ci_lower = result["ci_lower_95"]
    ci_upper = result["ci_upper_95"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Treatment Effect",
        f"{ate:,.2f}"
    )

    col2.metric(
        "95% CI Lower",
        f"{ci_lower:,.2f}"
    )

    col3.metric(
        "95% CI Upper",
        f"{ci_upper:,.2f}"
    )

    st.markdown("---")

    st.subheader("Treatment Effect Confidence Interval")

    fig_ci = go.Figure()

    fig_ci.add_trace(go.Scatter(
        x=[ci_lower, ci_upper],
        y=["Estimated Treatment Effect"] * 2,
        mode="lines",
        line=dict(color="#38bdf8", width=8),
        name="95% Confidence Interval"
    ))

    fig_ci.add_trace(go.Scatter(
        x=[ate],
        y=["Estimated Treatment Effect"],
        mode="markers",
        marker=dict(color="#fbbf24", size=16),
        name="ATE Estimate"
    ))

    fig_ci.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        height=300,
        xaxis_title="Estimated Effect",
        showlegend=True
    )

    st.plotly_chart(fig_ci, width="stretch")

    st.markdown("---")

    
    st.markdown("---")

    st.subheader("DML Robustness Checks")

    robustness_path = DATA_DIR / "dml_robustness_results.csv"

    if robustness_path.exists():

        robustness = pd.read_csv(robustness_path)

        st.caption(
            "Comparison of treatment-effect estimates under "
            "different control-variable specifications."
        )

        st.dataframe(
            robustness,
            width="stretch",
            hide_index=True
        )

        fig_robustness = px.bar(
            robustness,
            x="specification",
            y="ate_estimate",
            error_y=(
                robustness["ci_upper_95"] -
                robustness["ate_estimate"]
            ),
            error_y_minus=(
                robustness["ate_estimate"] -
                robustness["ci_lower_95"]
            ),
            title="ATE Across Model Specifications",
            color="specification"
        )

        fig_robustness.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#111827",
            height=400,
            xaxis_title="Model Specification",
            yaxis_title="Estimated Treatment Effect",
            showlegend=False
        )

        st.plotly_chart(
            fig_robustness,
            width="stretch"
        )

        st.info(
            "Interpretation: The estimated effect changes across "
            "control specifications. This indicates sensitivity "
            "to model specification and does not prove causality."
        )

    else:
        st.warning(
            "DML robustness results not found. "
            "Run Src/run_dml_robustness.py first."
        )

    st.subheader("Model Interpretation")

    if ci_lower <= 0 <= ci_upper:

        st.warning(
            "The 95% confidence interval includes zero. "
            "The estimate is not statistically distinguishable "
            "from zero at the 5% level."
        )

    else:

        st.info(
            "The 95% confidence interval does not include zero. "
            "Interpret the estimate in light of the model assumptions."
        )

    st.markdown("""
    <div class="info-card">
    <h4>Important Model Limitations</h4>
    <p>• The dataset is simulated.</p>
    <p>• Treatment assignment and available controls may limit
    causal identification.</p>
    <p>• The estimate is exploratory and should not be treated
    as proven real-world business impact.</p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "Algorithmic Pricing Causal Analysis Engine | "
    "Built with Python, Streamlit, Pandas and Plotly"
)

st.caption(
    "Disclaimer: All project datasets are simulated. "
    "Results are exploratory and do not establish real-world causality."
)
