
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.parquet"
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_config.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "ablation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = RESULTS_DIR / "class_weighting_results.csv"
RESULTS_JSON = RESULTS_DIR / "class_weighting_summary.json"

# ==================================================
# 2. LOAD CONFIGURATION
# ==================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

# ==================================================
# 3. LOAD TRAINING DATA
# ==================================================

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
    y = df[target_column].copy()

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    y = y.astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y

# ==================================================
# 4. CREATE MODEL PIPELINE
# ==================================================

def create_pipeline(params, scale_pos_weight):

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric=params["eval_metric"],
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        random_state=params["random_state"],
        scale_pos_weight=scale_pos_weight,
        n_jobs=1,
        verbosity=0,
    )

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", model),
    ])

# ==================================================
# 5. EVALUATE ONE EXPERIMENT
# ==================================================

def evaluate_experiment(
    X,
    y,
    params,
    cv,
    experiment_name,
    use_class_weighting,
):

    fold_results = []

    for fold_number, (train_indices, val_indices) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_indices]
        X_val = X.iloc[val_indices]

        y_train = y.iloc[train_indices]
        y_val = y.iloc[val_indices]

        # Calculate class weight using only this fold's
        # training labels.
        if use_class_weighting:

            negative_count = int((y_train == 0).sum())
            positive_count = int((y_train == 1).sum())

            scale_pos_weight = (
                negative_count / positive_count
            )

        else:
            scale_pos_weight = 1.0

        pipeline = create_pipeline(
            params,
            scale_pos_weight,
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        probabilities = pipeline.predict_proba(X_val)[:, 1]

        fold_metrics = {
            "experiment": experiment_name,
            "fold": fold_number,
            "scale_pos_weight": round(
                scale_pos_weight, 4
            ),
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

        fold_results.append(fold_metrics)

        print(
            f"{experiment_name} | Fold {fold_number} | "
            f"ROC-AUC: {fold_metrics['roc_auc']:.4f} | "
            f"Recall: {fold_metrics['recall']:.4f} | "
            f"F1: {fold_metrics['f1_score']:.4f}"
        )

    return fold_results

# ==================================================
# 6. RUN CLASS WEIGHTING EXPERIMENT
# ==================================================

def run_class_weighting_experiment():

    print("=" * 65)
    print("WEEK 2 - CLASS WEIGHTING ABLATION")
    print("=" * 65)

    start_time = time.perf_counter()

    config = load_config()

    X, y = load_training_data(config)

    params = config["model_parameters"]

    print(f"\nTraining samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Non-defective: {(y == 0).sum()}")
    print(f"Defective: {(y == 1).sum()}")

    print(f"Missing feature values: {X.isna().sum().sum()}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=params["random_state"],
    )

    all_results = []

    # Experiment A: Original baseline
    print("\n--- Experiment A: Baseline XGBoost ---")

    baseline_results = evaluate_experiment(
        X=X,
        y=y,
        params=params,
        cv=cv,
        experiment_name="Baseline",
        use_class_weighting=False,
    )

    all_results.extend(baseline_results)

    # Experiment B: Class-weighted XGBoost
    print("\n--- Experiment B: Class-Weighted XGBoost ---")

    weighted_results = evaluate_experiment(
        X=X,
        y=y,
        params=params,
        cv=cv,
        experiment_name="Class-Weighted",
        use_class_weighting=True,
    )

    all_results.extend(weighted_results)

    # ==================================================
    # 7. SAVE FOLD RESULTS
    # ==================================================

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    # ==================================================
    # 8. CALCULATE SUMMARY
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

    for experiment_name in [
        "Baseline",
        "Class-Weighted",
    ]:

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

    # Calculate improvement in each metric.
    improvements = {}

    for metric in metric_columns:

        baseline_mean = summary["Baseline"][metric]["mean"]

        weighted_mean = summary["Class-Weighted"][metric]["mean"]

        improvements[metric] = round(
            weighted_mean - baseline_mean,
            4,
        )

    execution_time = time.perf_counter() - start_time

    report = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "experiment": "Class Weighting Ablation",
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "cv_strategy": "5-Fold Stratified Cross-Validation",
        "random_state": params["random_state"],
        "threshold": 0.5,
        "class_weighting_method": (
            "Negative training samples / Positive training samples"
        ),
        "imputation": (
            "Median imputation fitted separately inside each fold"
        ),
        "baseline_parameters": params,
        "results": summary,
        "weighted_minus_baseline": improvements,
        "execution_time_seconds": round(
            execution_time, 4
        ),
    }

    with open(
        RESULTS_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    # ==================================================
    # 9. DISPLAY COMPARISON
    # ==================================================

    print("\n" + "=" * 65)
    print("CLASS WEIGHTING EXPERIMENT SUMMARY")
    print("=" * 65)

    comparison = []

    for experiment_name in [
        "Baseline",
        "Class-Weighted",
    ]:

        row = {"Experiment": experiment_name}

        for metric in metric_columns:
            row[metric] = summary[experiment_name][metric]["mean"]

        comparison.append(row)

    comparison_df = pd.DataFrame(comparison)

    print("\n")
    print(comparison_df.to_string(index=False))

    print("\nMetric improvements (Weighted - Baseline):")

    for metric, improvement in improvements.items():
        print(f"{metric}: {improvement:+.4f}")

    print(f"\nExecution time: {execution_time:.2f} seconds")

    print(f"\nCSV saved: {RESULTS_CSV}")
    print(f"JSON saved: {RESULTS_JSON}")

    print("\nClass weighting experiment completed successfully.")

# ==================================================
# 10. EXECUTION
# ==================================================

if __name__ == "__main__":
    run_class_weighting_experiment()