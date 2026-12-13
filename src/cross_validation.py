
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

from xgboost import XGBClassifier


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.parquet"
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_config.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "cross_validation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_JSON = RESULTS_DIR / "baseline_cv_results.json"
RESULTS_CSV = RESULTS_DIR / "baseline_cv_folds.csv"


# ==================================================
# 2. LOAD CONFIGURATION
# ==================================================

def load_config():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    if "model_parameters" not in config:
        raise KeyError(
            "The configuration must contain 'model_parameters'."
        )

    return config


# ==================================================
# 3. LOAD TRAINING DATA ONLY
# ==================================================

def load_training_data(config):

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    target_column = config["dataset"]["target_column"]

    df = pd.read_parquet(TRAIN_PATH)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' is missing."
        )

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    y = y.astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


# ==================================================
# 4. BUILD BASELINE XGBOOST MODEL
# ==================================================


def build_model(config):

    params = config["model_parameters"]

    model_params = {
        "n_estimators": params["n_estimators"],
        "max_depth": params["max_depth"],
        "learning_rate": params["learning_rate"],
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "eval_metric": params["eval_metric"],
        "random_state": params["random_state"],
        "objective": "binary:logistic",
        "n_jobs": 1,
        "verbosity": 0,
    }

    return XGBClassifier(**model_params)



# ==================================================
# 5. RUN 5-FOLD STRATIFIED CROSS-VALIDATION
# ==================================================

def run_cross_validation():

    print("=" * 60)
    print("WEEK 2 - BASELINE 5-FOLD CROSS-VALIDATION")
    print("=" * 60)

    config = load_config()
    X, y = load_training_data(config)

    print(f"\nTraining samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Non-defective: {(y == 0).sum()}")
    print(f"Defective: {(y == 1).sum()}")

    random_state = config["model_parameters"]["random_state"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    fold_results = []

    total_start = time.perf_counter()

    for fold_number, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        print(f"\nProcessing Fold {fold_number}/5...")

        X_train_fold = X.iloc[train_idx].copy()
        X_val_fold = X.iloc[val_idx].copy()

        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        # Fit imputer on this fold's training data only.
        imputer = SimpleImputer(strategy="median")

        X_train_fold = imputer.fit_transform(X_train_fold)
        X_val_fold = imputer.transform(X_val_fold)

        model = build_model(config)

        fold_start = time.perf_counter()

        model.fit(X_train_fold, y_train_fold)

        probabilities = model.predict_proba(X_val_fold)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        fold_time = time.perf_counter() - fold_start

        metrics = {
            "fold": fold_number,
            "training_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "roc_auc": float(
                roc_auc_score(y_val_fold, probabilities)
            ),
            "accuracy": float(
                accuracy_score(y_val_fold, predictions)
            ),
            "precision": float(
                precision_score(
                    y_val_fold, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_val_fold, predictions, zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(
                    y_val_fold, predictions, zero_division=0
                )
            ),
            "mcc": float(
                matthews_corrcoef(y_val_fold, predictions)
            ),
            "training_time_seconds": round(fold_time, 4),
        }

        fold_results.append(metrics)

        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1-score: {metrics['f1_score']:.4f}")
        print(f"MCC: {metrics['mcc']:.4f}")

    total_time = time.perf_counter() - total_start

    # ==================================================
    # 6. SAVE FOLD RESULTS
    # ==================================================

    results_df = pd.DataFrame(fold_results)

    results_df.to_csv(RESULTS_CSV, index=False)

    metric_columns = [
        "roc_auc",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "mcc",
    ]

    summary = {}

    for metric in metric_columns:

        summary[metric] = {
            "mean": round(
                float(results_df[metric].mean()), 6
            ),
            "std": round(
                float(results_df[metric].std()), 6
            ),
        }

    final_results = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "experiment": "Week 2 Baseline 5-Fold Stratified Cross-Validation",
        "dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "number_of_samples": len(X),
        "number_of_features": X.shape[1],
        "number_of_folds": 5,
        "random_state": random_state,
        "shuffle": True,
        "imputation_strategy": "Median",
        "imputer_fitted_on_each_fold_training_subset": True,
        "classification_threshold": 0.5,
        "primary_metric": "ROC-AUC",
        "model_parameters": config["model_parameters"],
        "class_weighting_applied": False,
        "fold_results": fold_results,
        "summary": summary,
        "total_execution_time_seconds": round(total_time, 4),
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as file:
        json.dump(final_results, file, indent=4)

    # ==================================================
    # 7. DISPLAY FINAL SUMMARY
    # ==================================================

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    for metric, values in summary.items():

        print(
            f"{metric}: "
            f"{values['mean']:.4f} "
            f"+/- {values['std']:.4f}"
        )

    print(f"\nTotal execution time: {total_time:.2f} seconds")

    print(f"\nCSV saved: {RESULTS_CSV}")
    print(f"JSON saved: {RESULTS_JSON}")

    print("\nCross-validation completed successfully.")


# ==================================================
# 8. EXECUTION
# ==================================================

if __name__ == "__main__":
    run_cross_validation()
