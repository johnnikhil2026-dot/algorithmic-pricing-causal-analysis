
from pathlib import Path

import numpy as np
import pandas as pd

from econml.dml import LinearDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


def run_model(Y, T, X, W, specification):

    model_y = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    model_t = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model = LinearDML(
        model_y=model_y,
        model_t=model_t,
        discrete_treatment=True,
        cv=3,
        random_state=42
    )

    model.fit(
        Y=Y,
        T=T,
        X=X,
        W=W,
        inference="auto"
    )

    effects = np.asarray(
        model.effect(X, T0=0, T1=1)
    ).reshape(-1)

    ate = float(np.mean(effects))

    lower, upper = model.ate_interval(
        X=X,
        T0=0,
        T1=1,
        alpha=0.05
    )

    return {
        "specification": specification,
        "observations": len(Y),
        "ate_estimate": ate,
        "ci_lower_95": float(np.asarray(lower).mean()),
        "ci_upper_95": float(np.asarray(upper).mean())
    }


def main():

    input_file = Path(
        "Data/Processed/causal_pricing_dataset.csv"
    )

    output_dir = Path("Data/Processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file)
    df["date"] = pd.to_datetime(df["date"])

    Y = df["revenue"].astype(float)
    T = df["treated"].astype(int)

    X = pd.get_dummies(
        df[["product"]],
        columns=["product"],
        drop_first=True,
        dtype=float
    )

    X["month_sin"] = np.sin(
        2 * np.pi * df["date"].dt.month / 12
    )

    X["month_cos"] = np.cos(
        2 * np.pi * df["date"].dt.month / 12
    )

    all_controls = [
        "price",
        "promotion",
        "competitor_price",
        "competitor_promotion",
        "competitor_discount"
    ]

    W_full = df[all_controls].astype(float)

    W_reduced = df[
        ["price", "promotion"]
    ].astype(float)

    valid = (
        Y.notna()
        & T.notna()
        & X.notna().all(axis=1)
        & W_full.notna().all(axis=1)
    )

    Y = Y.loc[valid]
    T = T.loc[valid]
    X = X.loc[valid]
    W_full = W_full.loc[valid]
    W_reduced = W_reduced.loc[valid]

    if T.nunique() != 2:
        raise ValueError(
            "Treatment must contain both 0 and 1."
        )

    print("Dataset shape:", len(Y))
    print("Treated observations:", int((T == 1).sum()))
    print("Control observations:", int((T == 0).sum()))

    specifications = [
        ("Baseline_All_Controls", W_full),
        ("Reduced_Controls", W_reduced),
        ("No_Controls", None)
    ]

    results = []

    for name, W in specifications:

        print(f"\nRunning specification: {name}")

        result = run_model(
            Y=Y,
            T=T,
            X=X,
            W=W,
            specification=name
        )

        results.append(result)

        print("ATE:", round(result["ate_estimate"], 2))
        print(
            "95% CI:",
            round(result["ci_lower_95"], 2),
            "to",
            round(result["ci_upper_95"], 2)
        )

    results_df = pd.DataFrame(results)

    output_path = (
        output_dir / "dml_robustness_results.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\n=== DML ROBUSTNESS RESULTS ===")
    print(results_df.round(2).to_string(index=False))

    print(f"\nResults saved to: {output_path}")

    print(
        "\nNote: These are exploratory specification checks "
        "using simulated data, not proof of causal impact."
    )


if __name__ == "__main__":
    main()
