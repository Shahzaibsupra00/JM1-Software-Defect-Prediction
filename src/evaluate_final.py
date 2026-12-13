
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "configs" / "final_model_config.json"
TEST_PATH = PROJECT_ROOT / "data" / "splits" / "test.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "final_xgboost_pipeline.joblib"

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PREDICTIONS_DIR = PROJECT_ROOT / "results" / "metrics"
CM_DIR = PROJECT_ROOT / "results" / "confusion_matrix"
ROC_DIR = PROJECT_ROOT / "results" / "roc_curves"
PR_DIR = PROJECT_ROOT / "results" / "precision_recall"

EVALUATION_PATH = METRICS_DIR / "final_evaluation.json"
PREDICTIONS_PATH = PREDICTIONS_DIR / "final_test_predictions.csv"
CM_CSV_PATH = CM_DIR / "final_confusion_matrix.csv"


def main():
    print("=" * 65)
    print("WEEK 3 - FINAL HOLDOUT TEST EVALUATION")
    print("=" * 65)

    # Create output directories
    for directory in [METRICS_DIR, CM_DIR, ROC_DIR, PR_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # Load frozen configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    threshold = config["classification"]["decision_threshold"]
    target_column = config.get("target_column", "defects")

    # Load final trained model
    model = joblib.load(MODEL_PATH)

    # Load holdout test data
    test_df = pd.read_parquet(TEST_PATH)

    if target_column not in test_df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    X_test = test_df.drop(columns=[target_column])
    y_test = test_df[target_column].astype(int)

    print(f"\nTest samples: {len(X_test)}")
    print(f"Number of features: {X_test.shape[1]}")
    print(f"Decision threshold: {threshold:.2f}")

    # Generate predictions
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Calculate metrics
    roc_auc = roc_auc_score(y_test, probabilities)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    mcc = matthews_corrcoef(y_test, predictions)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    avg_precision = average_precision_score(y_test, probabilities)

    # Save predictions
    prediction_df = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "probability_defective": probabilities
    })

    prediction_df.to_csv(PREDICTIONS_PATH, index=False)

    # Save confusion matrix CSV
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Non-defective", "Actual Defective"],
        columns=["Predicted Non-defective", "Predicted Defective"]
    )
    cm_df.to_csv(CM_CSV_PATH)

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues")

    ax.set_title("Final XGBoost - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Non-defective", "Defective"])
    ax.set_yticklabels(["Non-defective", "Defective"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(CM_DIR / "final_confusion_matrix.png", dpi=300)
    plt.close(fig)

    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_test, probabilities)

    roc_df = pd.DataFrame({
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "threshold": roc_thresholds
    })
    roc_df.to_csv(ROC_DIR / "final_roc_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"XGBoost (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set_title("Final XGBoost - ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROC_DIR / "final_roc_curve.png", dpi=300)
    plt.close(fig)

    # Precision-recall curve
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
        y_test, probabilities
    )

    pr_df = pd.DataFrame({
        "precision": pr_precision[:-1],
        "recall": pr_recall[:-1],
        "threshold": pr_thresholds
    })
    pr_df.to_csv(PR_DIR / "final_pr_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(pr_recall, pr_precision,
            label=f"Average Precision = {avg_precision:.4f}")
    ax.set_title("Final XGBoost - Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PR_DIR / "final_precision_recall_curve.png", dpi=300)
    plt.close(fig)

    # Complete evaluation summary
    results = {
        "project": config["project"],
        "model": config["selected_model"],
        "evaluation_dataset": "data/splits/test.parquet",
        "test_samples": int(len(X_test)),
        "number_of_features": int(X_test.shape[1]),
        "decision_threshold": float(threshold),
        "primary_metric": "ROC-AUC",
        "metrics": {
            "roc_auc": float(roc_auc),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "mcc": float(mcc),
            "average_precision": float(avg_precision)
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        },
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Non-defective", "Defective"],
            output_dict=True,
            zero_division=0
        ),
        "test_set_note": (
            "The holdout set was previously evaluated for the Week 1 "
            "baseline. This is the final evaluation of the frozen model."
        )
    }

    with open(EVALUATION_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display results
    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"MCC:       {mcc:.4f}")
    print(f"Avg Precision: {avg_precision:.4f}")

    print("\nConfusion Matrix:")
    print(cm)
    print(f"\nTN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

    print("\nSaved evaluation:", EVALUATION_PATH)
    print("Saved predictions:", PREDICTIONS_PATH)
    print("Saved confusion matrix:", CM_DIR / "final_confusion_matrix.png")
    print("Saved ROC curve:", ROC_DIR / "final_roc_curve.png")
    print("Saved PR curve:", PR_DIR / "final_precision_recall_curve.png")

    print("\nFinal holdout evaluation completed.")


if __name__ == "__main__":
    main()
