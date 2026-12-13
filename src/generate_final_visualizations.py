
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

# ============================================================
# WEEK 3 - FINAL VISUALIZATIONS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    PROJECT_ROOT / "results" / "metrics" / "final_test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "final_visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300


def find_column(dataframe, candidates, description):
    """Find a CSV column using common possible column names."""

    normalized = {
        column.lower().replace("_", "").replace(" ", ""): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace("_", "").replace(" ", "")
        if key in normalized:
            return normalized[key]

    raise ValueError(
        f"Could not find the {description} column.\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def save_figure(filename):
    """Save the current matplotlib figure."""

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=DPI,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Saved: {filename}")


# ============================================================
# LOAD FINAL TEST PREDICTIONS
# ============================================================

print("=" * 65)
print("WEEK 3 - FINAL VISUALIZATION GENERATION")
print("=" * 65)

if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {PREDICTIONS_PATH}"
    )

df = pd.read_csv(PREDICTIONS_PATH)

print(f"\nTest records: {len(df)}")
print(f"Available columns: {list(df.columns)}")

actual_column = find_column(
    df,
    ["y_true", "actual", "actual_label", "true_label", "defects"],
    "actual label"
)

predicted_column = find_column(
    df,
    ["y_pred", "predicted", "predicted_label", "prediction"],
    "predicted label"
)

probability_column = find_column(
    df,
    [
        "y_probability",
        "y_prob",
        "probability",
        "defect_probability",
        "predicted_probability",
        "probability_defect",
        "probability_defective",
    ],
    "prediction probability"
)

y_true = df[actual_column].astype(int).to_numpy()
y_pred = df[predicted_column].astype(int).to_numpy()
y_probability = df[probability_column].astype(float).to_numpy()

if not np.isfinite(y_probability).all():
    raise ValueError("Prediction probabilities contain invalid values.")

if not np.isin(y_true, [0, 1]).all():
    raise ValueError("Actual labels must contain only 0 and 1.")

if not np.isin(y_pred, [0, 1]).all():
    raise ValueError("Predicted labels must contain only 0 and 1.")

# ============================================================
# 1. FINAL ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(y_true, y_probability)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(
    fpr,
    tpr,
    linewidth=2.5,
    label=f"Final Tuned XGBoost (AUC = {roc_auc:.4f})"
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)

plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("Final Model - ROC Curve", fontsize=14)
plt.legend(loc="lower right")
plt.grid(alpha=0.25)

save_figure("final_roc_curve.png")


# ============================================================
# 2. PRECISION-RECALL CURVE
# ============================================================

precision, recall, _ = precision_recall_curve(
    y_true,
    y_probability
)

average_precision = auc(recall[::-1], precision[::-1])
positive_rate = np.mean(y_true)

plt.figure(figsize=(8, 6))
plt.plot(
    recall,
    precision,
    linewidth=2.5,
    label=f"Final Tuned XGBoost (AUC = {average_precision:.4f})"
)
plt.axhline(
    y=positive_rate,
    linestyle="--",
    linewidth=1.5,
    label=f"Positive Class Prevalence = {positive_rate:.4f}"
)

plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Final Model - Precision-Recall Curve", fontsize=14)
plt.legend(loc="upper right")
plt.grid(alpha=0.25)

save_figure("final_precision_recall_curve.png")


# ============================================================
# 3. FINAL CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
fig.colorbar(image, ax=ax)

ax.set(
    xticks=[0, 1],
    yticks=[0, 1],
    xticklabels=["Predicted Non-Defective", "Predicted Defective"],
    yticklabels=["Actual Non-Defective", "Actual Defective"],
    xlabel="Predicted Label",
    ylabel="Actual Label",
    title="Final Model - Confusion Matrix"
)

threshold = cm.max() / 2

for row in range(2):
    for column in range(2):
        ax.text(
            column,
            row,
            str(cm[row, column]),
            ha="center",
            va="center",
            fontsize=14,
            color="white" if cm[row, column] > threshold else "black"
        )

save_figure("final_confusion_matrix.png")


# ============================================================
# 4. PREDICTION PROBABILITY DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    y_probability[y_true == 0],
    bins=25,
    alpha=0.65,
    label="Non-Defective Modules",
    density=True
)

plt.hist(
    y_probability[y_true == 1],
    bins=25,
    alpha=0.65,
    label="Defective Modules",
    density=True
)

plt.axvline(
    x=0.50,
    linestyle="--",
    linewidth=2,
    label="Classification Threshold = 0.50"
)

plt.xlabel("Predicted Probability of Defect", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.title("Prediction Probability Distribution", fontsize=14)
plt.legend()
plt.grid(alpha=0.25)

save_figure("prediction_probability_distribution.png")


# ============================================================
# 5. CROSS-VALIDATION ROC-AUC COMPARISON
# ============================================================

experiments = [
    "Baseline",
    "Class Weighted",
    "Depth 3",
    "Depth 4",
    "Depth 6",
]

roc_auc_scores = [
    0.6934,
    0.6918,
    0.6943,
    0.6934,
    0.6894,
]

plt.figure(figsize=(9, 6))

bars = plt.bar(experiments, roc_auc_scores)

plt.ylabel("Mean 5-Fold CV ROC-AUC", fontsize=12)
plt.xlabel("Experiment", fontsize=12)
plt.title("Cross-Validation ROC-AUC Comparison", fontsize=14)
plt.ylim(0.65, 0.72)
plt.grid(axis="y", alpha=0.25)

for bar, score in zip(bars, roc_auc_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{score:.4f}",
        ha="center",
        fontsize=10
    )

save_figure("cross_validation_roc_auc_comparison.png")


# ============================================================
# 6. RECALL AND F1-SCORE COMPARISON
# ============================================================

recall_scores = [
    0.1433,
    0.5452,
    0.1364,
    0.1433,
    0.1695,
]

f1_scores = [
    0.2247,
    0.4448,
    0.2183,
    0.2247,
    0.2554,
]

x = np.arange(len(experiments))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    recall_scores,
    width,
    label="Recall"
)

plt.bar(
    x + width / 2,
    f1_scores,
    width,
    label="F1-Score"
)

plt.xticks(x, experiments)
plt.ylabel("Score", fontsize=12)
plt.xlabel("Experiment", fontsize=12)
plt.title("Recall and F1-Score Comparison", fontsize=14)
plt.ylim(0, 0.65)
plt.legend()
plt.grid(axis="y", alpha=0.25)

save_figure("recall_f1_comparison.png")


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("FINAL VISUALIZATIONS GENERATED SUCCESSFULLY")
print("=" * 65)

print(f"\nOutput directory: {OUTPUT_DIR}")
print("Total charts generated: 6")
