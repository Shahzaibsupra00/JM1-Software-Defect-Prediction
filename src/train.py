
"""
JM1 XGBoost Baseline Model Training

Trains the initial XGBoost classifier using only the
preprocessed training dataset.

The held-out test dataset is not accessed in this script.
"""

import json
import time
from pathlib import Path

import pandas as pd
import xgboost as xgb


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = PROJECT_ROOT / "data" / "splits" / "train.parquet"

MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_FILE = MODEL_DIR / "xgboost_baseline.json"

TRAINING_REPORT = RESULTS_DIR / "baseline_training.json"

TARGET_COLUMN = "defects"


# --------------------------------------------------
# BASELINE MODEL PARAMETERS
# --------------------------------------------------

BASELINE_PARAMETERS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": 42,
    "objective": "binary:logistic"
}


# --------------------------------------------------
# BASELINE TRAINING
# --------------------------------------------------

def train_baseline():

    print("=" * 60)
    print("JM1 XGBOOST BASELINE MODEL TRAINING")
    print("=" * 60)

    # --------------------------------------------------
    # 1. CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. VERIFY TRAINING DATA
    # --------------------------------------------------

    if not TRAIN_FILE.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    print("\nLoading training dataset...")

    train_df = pd.read_parquet(TRAIN_FILE)

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    print("Training dataset loaded successfully.")
    print("Training rows:", len(train_df))
    print("Training columns:", len(train_df.columns))

    # --------------------------------------------------
    # 3. SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    X_train = train_df.drop(
        columns=[TARGET_COLUMN]
    )

    y_train = train_df[TARGET_COLUMN]

    if X_train.empty:
        raise ValueError("No training features found.")

    if X_train.isnull().any().any():
        raise ValueError(
            "Missing values detected in training features."
        )

    if y_train.isnull().any():
        raise ValueError(
            "Missing values detected in training target."
        )

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(
            "Training target must contain both classes 0 and 1."
        )

    print("\nFeature count:", X_train.shape[1])

    print("\nTraining class distribution:")
    print(
        y_train.value_counts().sort_index().to_string()
    )

    # --------------------------------------------------
    # 4. INITIALIZE XGBOOST CLASSIFIER
    # --------------------------------------------------

    print("\nInitializing XGBoost classifier...")

    model = xgb.XGBClassifier(
        **BASELINE_PARAMETERS
    )

    print("\nBaseline parameters:")

    for parameter, value in BASELINE_PARAMETERS.items():
        print(f"{parameter}: {value}")

    # --------------------------------------------------
    # 5. TRAIN MODEL
    # --------------------------------------------------

    print("\nStarting baseline training...")

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        verbose=False
    )

    end_time = time.perf_counter()

    training_time_seconds = end_time - start_time

    print("\nModel training completed successfully.")

    # --------------------------------------------------
    # 6. SAVE TRAINED MODEL
    # --------------------------------------------------

    print("\nSaving trained model...")

    model.save_model(str(MODEL_FILE))

    if not MODEL_FILE.exists():
        raise RuntimeError(
            "Model file was not created."
        )

    if MODEL_FILE.stat().st_size == 0:
        raise RuntimeError(
            "Saved model file is empty."
        )

    print("Model saved:", MODEL_FILE)

    # --------------------------------------------------
    # 7. SAVE TRAINING INFORMATION
    # --------------------------------------------------

    class_distribution = {
        str(label): int(count)
        for label, count in (
            y_train.value_counts().sort_index().items()
        )
    }

    training_report = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "dataset_id": 1053,
        "model": "XGBoost Classifier",
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "target_column": TARGET_COLUMN,
        "number_of_training_rows": len(X_train),
        "number_of_features": X_train.shape[1],
        "training_class_distribution": class_distribution,
        "baseline_parameters": BASELINE_PARAMETERS,
        "class_weighting_applied": False,
        "training_time_seconds": round(
            training_time_seconds, 4
        ),
        "saved_model": "models/xgboost_baseline.json",
        "training_status": "successful"
    }

    with open(
        TRAINING_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            training_report,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 8. FINAL TRAINING REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("BASELINE MODEL TRAINING REPORT")
    print("=" * 60)

    print("Model: XGBoost Classifier")
    print("Training rows:", len(X_train))
    print("Features:", X_train.shape[1])

    print(
        "Training time:",
        round(training_time_seconds, 4),
        "seconds"
    )

    print("Class weighting: Not applied")
    print("Test dataset accessed: No")

    print("\nGenerated files:")
    print("- models/xgboost_baseline.json")
    print("- results/metrics/baseline_training.json")

    print("\nBaseline training completed successfully.")
    print("=" * 60)


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    train_baseline()
