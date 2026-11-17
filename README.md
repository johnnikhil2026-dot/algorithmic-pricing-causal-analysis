# Algorithmic Pricing — Causal Analysis Engine

## Project Overview

This project uses synthetic retail transaction and competitor pricing data to investigate the relationship between pricing strategies and revenue.

The project applies **Synthetic Control Analysis** to estimate how revenue in Coimbatore compares with a counterfactual estimate constructed from other regions after a simulated treatment beginning on July 1, 2025.

> **Data disclaimer:** This project uses simulated data for educational and portfolio purposes. The findings are preliminary estimates, not evidence of actual business impact.

## Business Problem

Retail businesses need to understand whether a pricing strategy is associated with a change in revenue. A simple before-and-after comparison may be misleading because revenue can change for other reasons.

This project demonstrates a causal-analysis workflow that compares the treated region with a synthetic counterfactual built from other regions.

## Project Objectives

- Prepare and validate regional retail transaction data.
- Combine internal transaction data with competitor pricing information.
- Define a treatment region and treatment period.
- Build a Synthetic Control model using pre-treatment revenue.
- Compare actual and synthetic revenue after treatment.
- Run placebo tests across regions to examine how the estimates compare.
- Communicate findings and limitations transparently.

## Dataset

The project uses simulated data covering January 1, 2025, to December 31, 2025.

- **Regions:** Chennai, Coimbatore, Madurai, Salem, Trichy, Erode, Tirunelveli, and Vellore.
- **Products:** Product_A, Product_B, Product_C, and Product_D.
- **Treatment region:** Coimbatore.
- **Treatment start date:** July 1, 2025.
- **Pre-treatment period:** January–June 2025.
- **Post-treatment period:** July–December 2025.

The processed dataset includes revenue, price, units sold, promotions, competitor pricing, competitor promotions, and treatment-period indicators.

## Methodology

1. Generate regional transaction and competitor pricing datasets.
2. Prepare and validate the processed analytical dataset.
3. Aggregate revenue by date and region.
4. Use pre-treatment data to construct a synthetic Coimbatore from donor regions.
5. Compare actual Coimbatore revenue with the synthetic counterfactual.
6. Evaluate placebo-region results as a diagnostic.
7. Document findings, assumptions, and limitations.

## Tools and Technologies

- Python
- Pandas
- NumPy
- SciPy
- Matplotlib
- Git and GitHub
- Synthetic Control methodology
- Power BI — planned for a future dashboard stage

## Preliminary Results

The current simulated-data analysis produced these estimates:

- Estimated average post-treatment revenue difference for Coimbatore: approximately **+₹217.73 per day**.
- Estimated cumulative post-treatment difference: approximately **+₹40,064**.
- Estimated difference relative to total synthetic counterfactual revenue: approximately **+0.98%**.
- Pre-treatment RMSE for Coimbatore: approximately **₹1,638.35**.
- Placebo testing shows that other regions also have post-treatment gaps, including a larger positive gap for Chennai.

These figures are preliminary model outputs. The placebo results do not establish that the estimated difference was caused by the treatment. Additional robustness checks and careful interpretation are required.

## Visualizations and Outputs

- `Reports/actual_vs_synthetic_revenue.png` — actual versus synthetic daily revenue.
- `Data/Processed/synthetic_control_weights.csv` — synthetic-control donor weights.
- `Data/Processed/synthetic_control_comparison.csv` — daily actual and synthetic revenue.
- `Data/Processed/placebo_test_results.csv` — placebo-test diagnostic results.

## Project Structure

```text
algorithmic-pricing-causal-analysis/
├── Data/
│   ├── Raw/
│   └── Processed/
├── Reports/
├── Src/
├── README.md
└── .gitignore
```

## Limitations

- The dataset is simulated and does not represent a real company's operations.
- Synthetic Control results depend on donor-region selection and pre-treatment fit.
- Placebo tests are diagnostic and do not, by themselves, establish statistical significance.
- The estimated revenue difference should not be interpreted as proven causal impact.
- Further sensitivity checks and model validation are needed before drawing stronger conclusions.

## Future Improvements

- Add additional placebo and sensitivity analyses.
- Evaluate pre-treatment fit and alternative donor pools.
- Build an interactive Power BI dashboard.
- Improve automated validation and reproducibility.
- Present results in a concise business-facing report.

## Author

**John Nikhil**

GitHub: [johnnikhil2026-dot](https://github.com/johnnikhil2026-dot)
## Project Status

**Status: Completed – Exploratory Analytics Prototype**

The Algorithmic Pricing Causal Analysis project has successfully implemented:

- Data generation, cleaning and preprocessing
- Synthetic Control Analysis
- Placebo Testing and Model Validation
- Double Machine Learning (DML)
- Interactive Streamlit Dashboard using Plotly
- Power BI Dashboard
- GitHub version control and documentation

**Technologies:** Python, Pandas, DoWhy, EconML, Streamlit, Plotly, Power BI, Git.

**Note:** This project uses simulated data. The analytical results are exploratory and should not be interpreted as verified real-world causal effects.

Future improvements may include real-world business data, stronger causal identification and additional robustness testing.