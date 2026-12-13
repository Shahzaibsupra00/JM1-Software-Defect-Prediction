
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

RESULTS_DIR = PROJECT_ROOT / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = RESULTS_DIR / "model_complexity_results.csv"
RESULTS_JSON = RESULTS_DIR / "model_complexity_summary.json"


# ==================================================
# 2. LOAD CONFIGURATION AND DATA
# ==================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_training_data(config):

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {TRAIN_PATH}"
        )

    target_column = config["dataset"]["target_column"]

    df = pd.read_parquet(TRAIN_PATH)

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].astype(int).copy()

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


# ==================================================
# 3. BUILD XGBOOST MODEL
# ==================================================

def build_model(params, max_depth):

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric=params["eval_metric"],
        n_estimators=params["n_estimators"],
        max_depth=max_depth,
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        random_state=params["random_state"],
        n_jobs=1,
        verbosity=0,
    )


# ==================================================
# 4. EVALUATE ONE TREE DEPTH
# ==================================================

def evaluate_depth(X, y, params, cv, max_depth):

    fold_results = []

    experiment_name = f"Max-Depth-{max_depth}"

    for fold_number, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Fit imputer on training fold only.
        imputer = SimpleImputer(strategy="median")

        X_train_imputed = imputer.fit_transform(X_train)
        X_val_imputed = imputer.transform(X_val)

        # Class weighting is disabled for this experiment.
        model = build_model(params, max_depth)

        model.fit(X_train_imputed, y_train)

        probabilities = model.predict_proba(
            X_val_imputed
        )[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        metrics = {
            "experiment": experiment_name,
            "max_depth": max_depth,
            "fold": fold_number,

            "roc_auc": roc_auc_score(
                y_val, probabilities
            ),

            "accuracy": accuracy_score(
                y_val, predictions
            ),

            "precision": precision_score(
                y_val,
                predictions,
                zero_division=0,
            ),

            "recall": recall_score(
                y_val,
                predictions,
                zero_division=0,
            ),

            "f1_score": f1_score(
                y_val,
                predictions,
                zero_division=0,
            ),

            "mcc": matthews_corrcoef(
                y_val,
                predictions,
            ),
        }

        fold_results.append(metrics)

        print(
            f"{experiment_name} | Fold {fold_number}/5 "
            f"| ROC-AUC: {metrics['roc_auc']:.4f} "
            f"| F1: {metrics['f1_score']:.4f}"
        )

    return fold_results


# ==================================================
# 5. RUN MODEL COMPLEXITY ABLATION
# ==================================================

def run_model_complexity_ablation():

    print("=" * 65)
    print("WEEK 2 - MODEL COMPLEXITY ABLATION")
    print("=" * 65)

    start_time = time.perf_counter()

    config = load_config()

    X, y = load_training_data(config)

    params = config["model_parameters"]

    print(f"\nTraining samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Missing feature values: {X.isna().sum().sum()}")

    # Same folds for all experiments.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=params["random_state"],
    )

    # Compare shallow, baseline and deeper trees.
    depth_values = [3, 4, 6]

    all_results = []

    for max_depth in depth_values:

        print(f"\n--- Experiment: max_depth = {max_depth} ---")

        fold_results = evaluate_depth(
            X=X,
            y=y,
            params=params,
            cv=cv,
            max_depth=max_depth,
        )

        all_results.extend(fold_results)

    # ==================================================
    # 6. SAVE FOLD RESULTS
    # ==================================================

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    # ==================================================
    # 7. CALCULATE SUMMARY
    # ==================================================

    metric_columns = [
        "roc_auc",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "mcc",
    ]

    summary = {}

    for max_depth in depth_values:

        experiment_name = f"Max-Depth-{max_depth}"

        experiment_df = results_df[
            results_df["experiment"] == experiment_name
        ]

        summary[experiment_name] = {}

        for metric in metric_columns:

            summary[experiment_name][metric] = {
                "mean": round(
                    float(experiment_df[metric].mean()),
                    4,
                ),

                "std": round(
                    float(experiment_df[metric].std(ddof=1)),
                    4,
                ),
            }

    # Identify the highest mean ROC-AUC.
    best_experiment = max(
        summary,
        key=lambda name: summary[name]["roc_auc"]["mean"],
    )

    execution_time = time.perf_counter() - start_time

    report = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "experiment": "XGBoost Model Complexity Ablation",
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "cv_strategy": "5-Fold Stratified Cross-Validation",
        "random_state": params["random_state"],
        "tested_max_depth_values": depth_values,
        "other_model_parameters": params,
        "class_weighting_applied": False,
        "classification_threshold": 0.5,
        "imputation": "Median, fitted separately inside each fold",
        "results": summary,
        "best_mean_roc_auc_experiment": best_experiment,
        "execution_time_seconds": round(execution_time, 4),
    }

    with open(
        RESULTS_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    # ==================================================
    # 8. DISPLAY COMPARISON
    # ==================================================

    print("\n" + "=" * 65)
    print("MODEL COMPLEXITY ABLATION SUMMARY")
    print("=" * 65)

    comparison_rows = []

    for experiment_name, metrics in summary.items():

        row = {"Experiment": experiment_name}

        for metric in metric_columns:
            row[metric] = metrics[metric]["mean"]

        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)

    print("\n")
    print(comparison_df.to_string(index=False))

    print(
        f"\nHighest mean ROC-AUC: {best_experiment}"
    )

    print(f"\nExecution time: {execution_time:.2f} seconds")

    print(f"\nCSV saved: {RESULTS_CSV}")
    print(f"JSON saved: {RESULTS_JSON}")

    print("\nModel complexity ablation completed successfully.")


# ==================================================
# 9. EXECUTION
# ==================================================

if __name__ == "__main__":
    run_model_complexity_ablation()
