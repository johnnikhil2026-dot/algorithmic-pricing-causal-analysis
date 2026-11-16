from pathlib import Path

import numpy as np
import pandas as pd

from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


def main():

    # 1. Load processed dataset
    input_file = Path("Data/Processed/causal_pricing_dataset.csv")
    output_dir = Path("Data/Processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_file)
    df["date"] = pd.to_datetime(df["date"])
    Y = df["revenue"].astype(float)
    T = df["treated"].astype(int)
    if T.nunique() != 2:
        raise ValueError("Treatment must contain both 0 and 1.")
    X = pd.get_dummies(
        df[["product"]],
        columns=["product"],
        drop_first=True,
        dtype=float
    )

    X["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    X["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
    W = df[
        [
            "price",
            "promotion",
            "competitor_price",
            "competitor_promotion",
            "competitor_discount"
        ]
    ].astype(float)
    valid = (
        Y.notna()
        & T.notna()
        & X.notna().all(axis=1)
        & W.notna().all(axis=1)
    )

    df = df.loc[valid].copy()
    Y = Y.loc[valid]
    T = T.loc[valid]
    X = X.loc[valid]
    W = W.loc[valid]
    print("Dataset shape:", df.shape)
    print("Control observations:", int((T == 0).sum()))
    print("Treated observations:", int((T == 1).sum()))
    model_y = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    model_t = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    dml = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=True,
        cv=3,
        random_state=42
    )
    print("\nFitting Double Machine Learning model...")

    dml.fit(
        Y=Y,
        T=T,
        X=X,
        W=W,
        inference="auto"
    )
    effects = np.asarray(
        dml.effect(X, T0=0, T1=1)
    ).reshape(-1)

    ate = float(np.mean(effects))

    lower, upper = dml.ate_interval(
        X=X,
        T0=0,
        T1=1,
        alpha=0.05
    )

    lower = float(np.asarray(lower).mean())
    upper = float(np.asarray(upper).mean())
    summary = pd.DataFrame([{
        "method": "LinearDML",
        "outcome": "revenue",
        "treatment": "treated",
        "observations": len(df),
        "treated_observations": int((T == 1).sum()),
        "control_observations": int((T == 0).sum()),
        "ate_estimate": ate,
        "ci_lower_95": lower,
        "ci_upper_95": upper
    }])

    summary.to_csv(
        output_dir / "dml_analysis_results.csv",
        index=False
    )
    individual_results = df[
        ["date", "region", "product"]
    ].copy()

    individual_results["estimated_effect"] = effects

    individual_results.to_csv(
        output_dir / "dml_individual_effects.csv",
        index=False
    )

    print("\nDML ANALYSIS COMPLETED")
    print("---------------------")
    print("Average Treatment Effect:", round(ate, 2))
    print("95% Confidence Interval:", round(lower, 2), "to", round(upper, 2))
    print("\nFiles saved:")
    print("Data/Processed/dml_analysis_results.csv")
    print("Data/Processed/dml_individual_effects.csv")
if __name__ == "__main__":
    main()
