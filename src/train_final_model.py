
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "configs" / "final_model_config.json"
TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.parquet"

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_PATH = MODEL_DIR / "final_xgboost_pipeline.joblib"
SUMMARY_PATH = RESULTS_DIR / "final_training_summary.json"


def main():
    print("=" * 65)
    print("WEEK 3 - FINAL MODEL TRAINING")
    print("=" * 65)

    # Create output directories
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load frozen model configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    model_params = config["model_parameters"]

    # Load training data only
    train_df = pd.read_parquet(TRAIN_PATH)

    target_column = config.get("target_column", "defects")

    if target_column not in train_df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in training data."
        )

    X_train = train_df.drop(columns=[target_column])
    y_train = train_df[target_column].astype(int)

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Number of features: {X_train.shape[1]}")
    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    # Confirm that the expected target classes exist
    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Expected binary target labels 0 and 1.")

    # Build final model pipeline
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", XGBClassifier(**model_params))
        ]
    )

    print("\nSelected model: Tuned XGBoost Classifier")
    print("Starting final training...")

    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Save final trained pipeline
    joblib.dump(pipeline, MODEL_PATH)

    # Save training summary
    summary = {
        "project": config["project"],
        "dataset": config["dataset"],
        "openml_dataset_id": config["openml_dataset_id"],
        "model": config["selected_model"],
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "training_samples": int(len(X_train)),
        "number_of_features": int(X_train.shape[1]),
        "class_distribution": {
            str(label): int(count)
            for label, count in y_train.value_counts().sort_index().items()
        },
        "preprocessing": {
            "method": "SimpleImputer",
            "strategy": "median",
            "fitted_on": "complete_training_dataset"
        },
        "model_parameters": model_params,
        "decision_threshold": config["classification"]["decision_threshold"],
        "training_time_seconds": round(training_time, 4),
        "saved_model": "models/final_xgboost_pipeline.joblib",
        "training_status": "successful"
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING COMPLETED")
    print("=" * 65)

    print(f"Training time: {training_time:.4f} seconds")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Training summary: {SUMMARY_PATH}")
    print("\nTest dataset was not used.")


if __name__ == "__main__":
    main()
