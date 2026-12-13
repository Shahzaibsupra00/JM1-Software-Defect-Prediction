
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_PATH = PROJECT_ROOT / "data" / "splits" / "test.parquet"
PREDICTIONS_PATH = (
    PROJECT_ROOT / "results" / "metrics" / "final_test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "error_analysis"

SUMMARY_PATH = OUTPUT_DIR / "error_analysis_summary.json"
ERROR_CASES_PATH = OUTPUT_DIR / "error_cases.csv"
FEATURE_COMPARISON_PATH = OUTPUT_DIR / "feature_comparison.csv"
PLOT_PATH = OUTPUT_DIR / "prediction_probability_distribution.png"


def compare_features(X, outcomes):
    """Compare FN against TP and FP against TN for numeric features."""

    comparisons = []

    numeric_features = X.select_dtypes(include=np.number).columns

    comparison_pairs = [
        ("Defective", "FN", "TP"),
        ("Non-defective", "FP", "TN"),
    ]

    for actual_class, group_a, group_b in comparison_pairs:
        indices_a = outcomes == group_a
        indices_b = outcomes == group_b

        for feature in numeric_features:
            values_a = X.loc[indices_a, feature].dropna()
            values_b = X.loc[indices_b, feature].dropna()

            mean_a = float(values_a.mean()) if len(values_a) else None
            mean_b = float(values_b.mean()) if len(values_b) else None

            std_a = float(values_a.std()) if len(values_a) > 1 else 0.0
            std_b = float(values_b.std()) if len(values_b) > 1 else 0.0

            pooled_std = np.sqrt((std_a**2 + std_b**2) / 2)

            if pooled_std > 0 and mean_a is not None and mean_b is not None:
                effect_size = (mean_a - mean_b) / pooled_std
            else:
                effect_size = 0.0

            comparisons.append({
                "actual_class": actual_class,
                "comparison": f"{group_a} vs {group_b}",
                "feature": feature,
                f"{group_a}_mean": mean_a,
                f"{group_b}_mean": mean_b,
                "standardized_mean_difference": float(effect_size),
                "absolute_effect_size": abs(float(effect_size))
            })

    return pd.DataFrame(comparisons)


def main():
    print("=" * 65)
    print("WEEK 3 - FINAL MODEL ERROR ANALYSIS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load original holdout data and saved predictions
    test_df = pd.read_parquet(TEST_PATH)
    prediction_df = pd.read_csv(PREDICTIONS_PATH)

    target_column = "defects"

    if target_column not in test_df.columns:
        raise ValueError("Target column 'defects' not found.")

    if len(test_df) != len(prediction_df):
        raise ValueError(
            "Test data and prediction file have different row counts."
        )

    X_test = test_df.drop(columns=[target_column]).reset_index(drop=True)
    y_test = test_df[target_column].astype(int).reset_index(drop=True)

    # Verify row order and labels
    if not np.array_equal(
        y_test.to_numpy(),
        prediction_df["actual"].astype(int).to_numpy()
    ):
        raise ValueError(
            "Prediction labels do not match test data row order. "
            "Error analysis stopped."
        )

    predictions = prediction_df["predicted"].astype(int).to_numpy()
    probabilities = prediction_df["probability_defective"].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction probabilities contain invalid values.")

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    # Categorize prediction outcomes
    actual = y_test.to_numpy()

    outcomes = np.select(
        [
            (actual == 1) & (predictions == 1),
            (actual == 0) & (predictions == 0),
            (actual == 0) & (predictions == 1),
            (actual == 1) & (predictions == 0)
        ],
        ["TP", "TN", "FP", "FN"],
        default="Unknown"
    )

    if np.any(outcomes == "Unknown"):
        raise ValueError("Unknown prediction outcome detected.")

    # Create a complete prediction analysis table
    analysis_df = X_test.copy()
    analysis_df.insert(0, "test_row_index", np.arange(len(X_test)))
    analysis_df.insert(1, "actual", actual)
    analysis_df.insert(2, "predicted", predictions)
    analysis_df.insert(3, "probability_defective", probabilities)
    analysis_df.insert(4, "outcome", outcomes)

    # Extract all incorrect predictions
    error_cases = analysis_df[
        analysis_df["outcome"].isin(["FP", "FN"])
    ].copy()

    error_cases.to_csv(ERROR_CASES_PATH, index=False)

    # Compare feature distributions for error groups
    feature_comparison = compare_features(X_test, outcomes)
    feature_comparison = feature_comparison.sort_values(
        "absolute_effect_size",
        ascending=False
    )

    feature_comparison.to_csv(FEATURE_COMPARISON_PATH, index=False)

    # Count prediction outcomes
    counts = {
        label: int(np.sum(outcomes == label))
        for label in ["TP", "TN", "FP", "FN"]
    }

    # Summarize probability behavior
    probability_summary = {}

    for label in ["TP", "TN", "FP", "FN"]:
        values = probabilities[outcomes == label]

        probability_summary[label] = {
            "count": int(len(values)),
            "mean_probability": (
                float(np.mean(values)) if len(values) else None
            ),
            "median_probability": (
                float(np.median(values)) if len(values) else None
            )
        }

    # Summarize most prominent feature differences
    top_features = {}

    for comparison_name in [
        "FN vs TP",
        "FP vs TN"
    ]:
        selected = feature_comparison[
            feature_comparison["comparison"] == comparison_name
        ].head(5)

        top_features[comparison_name] = (
            selected[
                [
                    "feature",
                    "standardized_mean_difference",
                    "absolute_effect_size"
                ]
            ].to_dict(orient="records")
        )

    # Create probability distribution plot
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        probabilities[actual == 0],
        bins=30,
        alpha=0.6,
        label="Actual Non-defective"
    )

    ax.hist(
        probabilities[actual == 1],
        bins=30,
        alpha=0.6,
        label="Actual Defective"
    )

    ax.axvline(
        0.50,
        linestyle="--",
        label="Decision threshold (0.50)"
    )

    ax.set_title("Final XGBoost - Prediction Probability Distribution")
    ax.set_xlabel("Predicted Probability of Defect")
    ax.set_ylabel("Number of Records")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=300)
    plt.close(fig)

    # Save complete summary
    summary = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "model": "Final Tuned XGBoost",
        "evaluation_dataset": "data/splits/test.parquet",
        "test_samples": int(len(test_df)),
        "decision_threshold": 0.50,
        "prediction_outcome_counts": counts,
        "total_incorrect_predictions": int(len(error_cases)),
        "false_negative_rate": float(
            counts["FN"] / (counts["FN"] + counts["TP"])
        ) if counts["FN"] + counts["TP"] else None,
        "false_positive_rate": float(
            counts["FP"] / (counts["FP"] + counts["TN"])
        ) if counts["FP"] + counts["TN"] else None,
        "probability_summary": probability_summary,
        "top_feature_differences": top_features,
        "outputs": {
            "error_cases": "results/error_analysis/error_cases.csv",
            "feature_comparison": (
                "results/error_analysis/feature_comparison.csv"
            ),
            "probability_plot": (
                "results/error_analysis/"
                "prediction_probability_distribution.png"
            )
        }
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Display results
    print("\nPrediction outcome counts:")

    for label, count in counts.items():
        print(f"{label}: {count}")

    print(f"\nTotal incorrect predictions: {len(error_cases)}")

    print("\nFalse-negative rate:", round(
        summary["false_negative_rate"], 4
    ))

    print("False-positive rate:", round(
        summary["false_positive_rate"], 4
    ))

    print("\nTop feature differences:")
    print(feature_comparison.head(10).to_string(index=False))

    print("\nSaved outputs:")
    print(SUMMARY_PATH)
    print(ERROR_CASES_PATH)
    print(FEATURE_COMPARISON_PATH)
    print(PLOT_PATH)

    print("\nError analysis completed successfully.")


if __name__ == "__main__":
    main()
