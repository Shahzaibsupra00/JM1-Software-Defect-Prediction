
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
)
from sklearn.model_selection import StratifiedKFold

from xgboost import XGBClassifier


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.parquet"
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_config.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "threshold_analysis"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_CSV = RESULTS_DIR / "oof_predictions.csv"
RESULTS_CSV = RESULTS_DIR / "threshold_comparison.csv"
RESULTS_JSON = RESULTS_DIR / "threshold_analysis_summary.json"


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

    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].astype(int).copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    return X, y


# ==================================================
# 3. BUILD XGBOOST MODEL
# ==================================================

def build_model(params, scale_pos_weight):

    return XGBClassifier(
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


# ==================================================
# 4. GENERATE OUT-OF-FOLD PROBABILITIES
# ==================================================

def generate_oof_probabilities(
    X,
    y,
    params,
    cv,
    experiment_name,
    use_class_weighting,
):

    oof_probabilities = np.zeros(len(y), dtype=float)

    for fold_number, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Calculate class weight from fold training data only.
        if use_class_weighting:

            negative_count = int((y_train == 0).sum())
            positive_count = int((y_train == 1).sum())

            scale_pos_weight = negative_count / positive_count

        else:
            scale_pos_weight = 1.0

        # Fit imputer only on the fold's training data.
        imputer = SimpleImputer(strategy="median")

        X_train_imputed = imputer.fit_transform(X_train)
        X_val_imputed = imputer.transform(X_val)

        model = build_model(
            params,
            scale_pos_weight,
        )

        model.fit(X_train_imputed, y_train)

        probabilities = model.predict_proba(
            X_val_imputed
        )[:, 1]

        # Store probabilities in original training-row order.
        oof_probabilities[val_idx] = probabilities

        print(
            f"{experiment_name} | Fold {fold_number}/5 "
            f"| Completed"
        )

    return oof_probabilities


# ==================================================
# 5. CALCULATE THRESHOLD METRICS
# ==================================================

def evaluate_thresholds(y_true, probabilities, thresholds):

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": round(float(threshold), 2),

            "accuracy": accuracy_score(
                y_true, predictions
            ),

            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "f1_score": f1_score(
                y_true,
                predictions,
                zero_division=0,
            ),

            "mcc": matthews_corrcoef(
                y_true,
                predictions,
            ),
        })

    return pd.DataFrame(results)


# ==================================================
# 6. RUN THRESHOLD ANALYSIS
# ==================================================

def run_threshold_analysis():

    print("=" * 65)
    print("WEEK 2 - CLASSIFICATION THRESHOLD ANALYSIS")
    print("=" * 65)

    start_time = time.perf_counter()

    config = load_config()

    X, y = load_training_data(config)

    params = config["model_parameters"]

    print(f"\nTraining samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Missing feature values: {X.isna().sum().sum()}")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=params["random_state"],
    )

    # Experiment A: Baseline XGBoost
    print("\nGenerating baseline out-of-fold predictions...")

    baseline_probabilities = generate_oof_probabilities(
        X=X,
        y=y,
        params=params,
        cv=cv,
        experiment_name="Baseline",
        use_class_weighting=False,
    )

    # Experiment B: Class-weighted XGBoost
    print("\nGenerating class-weighted out-of-fold predictions...")

    weighted_probabilities = generate_oof_probabilities(
        X=X,
        y=y,
        params=params,
        cv=cv,
        experiment_name="Class-Weighted",
        use_class_weighting=True,
    )

    # Save OOF probabilities.
    predictions_df = pd.DataFrame({
        "actual_defects": y.to_numpy(),
        "baseline_probability": baseline_probabilities,
        "weighted_probability": weighted_probabilities,
    })

    predictions_df.to_csv(
        PREDICTIONS_CSV,
        index=False,
    )

    # Thresholds from 0.10 to 0.90.
    thresholds = np.round(
        np.arange(0.10, 0.901, 0.05),
        2,
    )

    all_results = []

    experiment_probabilities = {
        "Baseline": baseline_probabilities,
        "Class-Weighted": weighted_probabilities,
    }

    for experiment_name, probabilities in experiment_probabilities.items():

        threshold_df = evaluate_thresholds(
            y_true=y.to_numpy(),
            probabilities=probabilities,
            thresholds=thresholds,
        )

        threshold_df.insert(
            0,
            "experiment",
            experiment_name,
        )

        all_results.append(threshold_df)

    final_df = pd.concat(
        all_results,
        ignore_index=True,
    )

    final_df.to_csv(
        RESULTS_CSV,
        index=False,
    )

    # ==================================================
    # 7. IDENTIFY BEST EXPLORATORY THRESHOLDS
    # ==================================================

    summary = {}

    for experiment_name in [
        "Baseline",
        "Class-Weighted",
    ]:

        experiment_df = final_df[
            final_df["experiment"] == experiment_name
        ]

        best_f1_row = experiment_df.loc[
            experiment_df["f1_score"].idxmax()
        ]

        best_mcc_row = experiment_df.loc[
            experiment_df["mcc"].idxmax()
        ]

        summary[experiment_name] = {
            "threshold_0_50": (
                experiment_df[
                    experiment_df["threshold"] == 0.50
                ].iloc[0].to_dict()
            ),

            "best_f1": {
                "threshold": float(best_f1_row["threshold"]),
                "f1_score": float(best_f1_row["f1_score"]),
                "precision": float(best_f1_row["precision"]),
                "recall": float(best_f1_row["recall"]),
                "accuracy": float(best_f1_row["accuracy"]),
                "mcc": float(best_f1_row["mcc"]),
            },

            "best_mcc": {
                "threshold": float(best_mcc_row["threshold"]),
                "mcc": float(best_mcc_row["mcc"]),
                "f1_score": float(best_mcc_row["f1_score"]),
            },
        }

    execution_time = time.perf_counter() - start_time

    report = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "experiment": "Classification Threshold Analysis",
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "cv_strategy": "5-Fold Stratified Cross-Validation",
        "random_state": params["random_state"],
        "thresholds_tested": thresholds.tolist(),
        "probability_method": "Out-of-fold predictions",
        "imputation": "Median, fitted separately inside each fold",
        "class_weighting": (
            "Negative / Positive training samples, calculated per fold"
        ),
        "results": summary,
        "important_note": (
            "Best thresholds are exploratory selections using training "
            "out-of-fold predictions. Do not report their optimized "
            "metrics as independent final test performance. Freeze the "
            "chosen threshold before evaluating the holdout test set."
        ),
        "execution_time_seconds": round(execution_time, 4),
    }

    with open(
        RESULTS_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(report, file, indent=4)

    # ==================================================
    # 8. DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 65)
    print("THRESHOLD ANALYSIS SUMMARY")
    print("=" * 65)

    for experiment_name, experiment_summary in summary.items():

        print(f"\n{experiment_name}")

        print(
            "Best F1 threshold:",
            experiment_summary["best_f1"]["threshold"],
        )

        print(
            "Best F1-score:",
            round(
                experiment_summary["best_f1"]["f1_score"],
                4,
            ),
        )

        print(
            "Precision:",
            round(
                experiment_summary["best_f1"]["precision"],
                4,
            ),
        )

        print(
            "Recall:",
            round(
                experiment_summary["best_f1"]["recall"],
                4,
            ),
        )

        print(
            "Best MCC threshold:",
            experiment_summary["best_mcc"]["threshold"],
        )

        print(
            "Best MCC:",
            round(
                experiment_summary["best_mcc"]["mcc"],
                4,
            ),
        )

    print("\n" + "=" * 65)
    print("SAVED FILES")
    print("=" * 65)

    print(f"\nOOF predictions: {PREDICTIONS_CSV}")
    print(f"Threshold comparison: {RESULTS_CSV}")
    print(f"Summary: {RESULTS_JSON}")

    print(f"\nExecution time: {execution_time:.2f} seconds")

    print("\nThreshold analysis completed successfully.")


# ==================================================
# 9. EXECUTION
# ==================================================

if __name__ == "__main__":
    run_threshold_analysis()
