import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DATA_PATH = PROJECT_ROOT / "data" / "splits" / "test.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_baseline.json"

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "metrics"
CONFUSION_DIR = PROJECT_ROOT / "results" / "confusion_matrix"
ROC_DIR = PROJECT_ROOT / "results" / "roc_curves"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

TARGET_COLUMN = "defects"
SOURCE_ID_COLUMN = "_source_row_id"
THRESHOLD = 0.5


# --------------------------------------------------
# 2. CREATE OUTPUT DIRECTORIES
# --------------------------------------------------

for directory in [
    METRICS_DIR,
    PREDICTIONS_DIR,
    CONFUSION_DIR,
    ROC_DIR,
    PLOTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 3. CHECK REQUIRED INPUT FILES
# --------------------------------------------------

if not TEST_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_DATA_PATH}\n"
        "Complete Step 7 before running evaluation."
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}\n"
        "Complete Step 8 before running evaluation."
    )


# --------------------------------------------------
# 4. LOAD THE TRAINED MODEL AND TEST DATA
# --------------------------------------------------

print("\nLoading trained XGBoost model...")

model = XGBClassifier()
model.load_model(str(MODEL_PATH))

print("Model loaded successfully.")

print("\nLoading held-out test dataset...")

test_data = pd.read_parquet(TEST_DATA_PATH)

if TARGET_COLUMN not in test_data.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' is missing from test dataset."
    )

if test_data.empty:
    raise ValueError("The test dataset is empty.")


# --------------------------------------------------
# 5. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

y_test = test_data[TARGET_COLUMN].astype(int)

if not set(y_test.unique()).issubset({0, 1}):
    raise ValueError("Test target must contain only binary labels 0 and 1.")

if y_test.nunique() != 2:
    raise ValueError(
        "The test dataset must contain both classes (0 and 1) "
        "to calculate ROC-AUC."
    )

source_ids = (
    test_data[SOURCE_ID_COLUMN]
    if SOURCE_ID_COLUMN in test_data.columns
    else pd.Series(test_data.index, name="test_row_index")
)

X_test = test_data.drop(
    columns=[TARGET_COLUMN, SOURCE_ID_COLUMN],
    errors="ignore",
)

# Use the feature names stored in the trained XGBoost model
model_features = model.get_booster().feature_names

if model_features:
    missing_features = [
        feature for feature in model_features
        if feature not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Test dataset is missing model features: {missing_features}"
        )

    X_test = X_test[model_features]

if X_test.isnull().any().any():
    raise ValueError(
        "Test features contain missing values. "
        "Check the preprocessing output from Step 7."
    )

if not np.isfinite(X_test.to_numpy(dtype=float)).all():
    raise ValueError("Test features contain infinite or invalid values.")

print(f"\nTest rows: {len(X_test)}")
print(f"Test features: {X_test.shape[1]}")
print(f"Non-defective samples: {(y_test == 0).sum()}")
print(f"Defective samples: {(y_test == 1).sum()}")


# --------------------------------------------------
# 6. GENERATE TEST PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

evaluation_start = time.perf_counter()

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

evaluation_time = time.perf_counter() - evaluation_start


# --------------------------------------------------
# 7. CALCULATE EVALUATION METRICS
# --------------------------------------------------

roc_auc = roc_auc_score(y_test, y_prob)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0,
)

mcc = matthews_corrcoef(y_test, y_pred)


# --------------------------------------------------
# 8. GENERATE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1],
)

confusion_df = pd.DataFrame(
    cm,
    index=["Actual Non-defective (0)", "Actual Defective (1)"],
    columns=["Predicted Non-defective (0)", "Predicted Defective (1)"],
)

confusion_path = CONFUSION_DIR / "baseline_confusion_matrix.csv"
confusion_df.to_csv(confusion_path)


# --------------------------------------------------
# 9. GENERATE ROC CURVE DATA
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_data = pd.DataFrame({
    "false_positive_rate": fpr,
    "true_positive_rate": tpr,
    "threshold": thresholds,
})

roc_csv_path = ROC_DIR / "baseline_roc_data.csv"
roc_data.to_csv(roc_csv_path, index=False)


# --------------------------------------------------
# 10. SAVE PREDICTIONS
# --------------------------------------------------

predictions_df = pd.DataFrame({
    "source_row_id": source_ids.to_numpy(),
    "actual_defects": y_test.to_numpy(),
    "predicted_defects": y_pred,
    "defect_probability": y_prob,
})

predictions_path = PREDICTIONS_DIR / "baseline_test_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)


# --------------------------------------------------
# 11. GENERATE ROC CURVE PLOT
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"XGBoost Baseline (AUC = {roc_auc:.4f})",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier",
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost Baseline")
plt.legend()
plt.grid(True)
plt.tight_layout()

roc_plot_path = ROC_DIR / "baseline_roc_curve.png"
plt.savefig(roc_plot_path, dpi=300)
plt.close()


# --------------------------------------------------
# 12. GENERATE CONFUSION MATRIX PLOT
# --------------------------------------------------

plt.figure(figsize=(7, 6))

plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix - XGBoost Baseline")
plt.colorbar()

plt.xticks(
    [0, 1],
    ["Non-defective (0)", "Defective (1)"],
    rotation=15,
)

plt.yticks(
    [0, 1],
    ["Non-defective (0)", "Defective (1)"],
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for row in range(2):
    for column in range(2):
        plt.text(
            column,
            row,
            str(cm[row, column]),
            ha="center",
            va="center",
        )

plt.tight_layout()

confusion_plot_path = (
    CONFUSION_DIR / "baseline_confusion_matrix.png"
)

plt.savefig(confusion_plot_path, dpi=300)
plt.close()


# --------------------------------------------------
# 13. GENERATE CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Non-defective", "Defective"],
    output_dict=True,
    zero_division=0,
)


# --------------------------------------------------
# 14. SAVE EVALUATION METRICS
# --------------------------------------------------

metrics = {
    "project": "JM1 Software Defect Prediction",
    "dataset": "NASA PROMISE JM1",
    "openml_dataset_id": 1053,
    "model": "XGBoost Baseline",
    "evaluation_split": "Held-out test set",
    "test_rows": int(len(X_test)),
    "number_of_features": int(X_test.shape[1]),
    "threshold": THRESHOLD,
    "primary_metric": "ROC-AUC",
    "metrics": {
        "roc_auc": float(roc_auc),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "matthews_correlation_coefficient": float(mcc),
    },
    "confusion_matrix": {
        "true_negative": int(cm[0, 0]),
        "false_positive": int(cm[0, 1]),
        "false_negative": int(cm[1, 0]),
        "true_positive": int(cm[1, 1]),
    },
    "classification_report": report,
    "evaluation_time_seconds": float(evaluation_time),
    "training_performed_during_evaluation": False,
    "hyperparameter_tuning_performed": False,
}

metrics_path = METRICS_DIR / "baseline_evaluation.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 15. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("XGBOOST BASELINE EVALUATION RESULTS")
print("=" * 55)

print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"MCC:       {mcc:.4f}")

print("\nConfusion Matrix:")
print(confusion_df)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Non-defective", "Defective"],
        zero_division=0,
    )
)

print("\nEvaluation completed successfully.")

print("\nSaved files:")
print(f"Metrics:           {metrics_path}")
print(f"Predictions:       {predictions_path}")
print(f"Confusion matrix:  {confusion_path}")
print(f"Confusion plot:    {confusion_plot_path}")
print(f"ROC data:          {roc_csv_path}")
print(f"ROC plot:          {roc_plot_path}")