
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import randint, uniform, loguniform

from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.parquet"
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_config.json"

RESULTS_DIR = PROJECT_ROOT / "results" / "tuning"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_JSON = RESULTS_DIR / "tuning_summary.json"
RESULTS_CSV = RESULTS_DIR / "randomized_search_results.csv"
BEST_MODEL_PATH = MODELS_DIR / "xgboost_tuned_pipeline.joblib"


# ==================================================
# 2. LOAD CONFIGURATION
# ==================================================

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    required_sections = ["dataset", "model_parameters"]

    for section in required_sections:
        if section not in config:
            raise KeyError(
                f"Missing configuration section: {section}"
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

def create_pipeline(config):

    params = config["model_parameters"]

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric=params["eval_metric"],
        random_state=params["random_state"],
        n_jobs=1,
        verbosity=0,
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", model),
    ])

    return pipeline


# ==================================================
# 5. DEFINE HYPERPARAMETER SEARCH SPACE
# ==================================================

def get_parameter_distributions():

    return {
        "classifier__n_estimators": randint(100, 501),
        "classifier__max_depth": randint(3, 9),
        "classifier__learning_rate": loguniform(0.01, 0.20),
        "classifier__subsample": uniform(0.6, 0.4),
        "classifier__colsample_bytree": uniform(0.6, 0.4),
        "classifier__min_child_weight": randint(1, 9),
        "classifier__gamma": uniform(0.0, 0.5),
        "classifier__reg_lambda": loguniform(0.1, 10.0),
    }


# ==================================================
# 6. RUN RANDOMIZED SEARCH
# ==================================================

def run_hyperparameter_tuning():

    print("=" * 65)
    print("WEEK 2 - XGBOOST HYPERPARAMETER TUNING")
    print("=" * 65)

    config = load_config()
    X, y = load_training_data(config)

    print(f"\nTraining samples: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print(f"Non-defective: {(y == 0).sum()}")
    print(f"Defective: {(y == 1).sum()}")
    print(f"Missing feature values: {X.isna().sum().sum()}")

    random_state = config["model_parameters"]["random_state"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    pipeline = create_pipeline(config)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=get_parameter_distributions(),
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        random_state=random_state,
        n_jobs=-1,
        verbose=2,
        return_train_score=True,
        error_score="raise",
    )

    print("\nSearch configuration:")
    print("Search method: RandomizedSearchCV")
    print("Number of parameter combinations: 20")
    print("Cross-validation folds: 5")
    print("Primary scoring metric: ROC-AUC")
    print("Training dataset only: Yes")
    print("Held-out test dataset used: No")

    start_time = time.perf_counter()

    search.fit(X, y)

    execution_time = time.perf_counter() - start_time

    # ==================================================
    # 7. SAVE SEARCH RESULTS
    # ==================================================

    results_df = pd.DataFrame(search.cv_results_)

    results_df = results_df.sort_values(
        by="rank_test_score"
    )

    results_df.to_csv(RESULTS_CSV, index=False)

    # Save the best fitted pipeline.
    joblib.dump(search.best_estimator_, BEST_MODEL_PATH)

    best_params = {
        key.replace("classifier__", ""): value
        for key, value in search.best_params_.items()
    }

    summary = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "experiment": "XGBoost Randomized Hyperparameter Search",
        "training_dataset": "data/splits/train.parquet",
        "test_dataset_used": False,
        "number_of_training_samples": len(X),
        "number_of_features": X.shape[1],
        "search_method": "RandomizedSearchCV",
        "number_of_parameter_combinations": 20,
        "number_of_cv_folds": 5,
        "cv_strategy": "StratifiedKFold",
        "primary_metric": "ROC-AUC",
        "random_state": random_state,
        "imputation_strategy": "Median",
        "imputer_fitted_inside_each_cv_fold": True,
        "best_cv_roc_auc": float(search.best_score_),
        "best_parameters": best_params,
        "best_model_path": "models/xgboost_tuned_pipeline.joblib",
        "execution_time_seconds": round(execution_time, 4),
        "baseline_parameters": config["model_parameters"],
    }

    with open(RESULTS_JSON, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # ==================================================
    # 8. DISPLAY RESULTS
    # ==================================================

    print("\n" + "=" * 65)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 65)

    print(f"\nBest CV ROC-AUC: {search.best_score_:.4f}")

    print("\nBest Parameters:")

    for parameter, value in best_params.items():
        print(f"{parameter}: {value}")

    print(f"\nExecution time: {execution_time:.2f} seconds")

    print(f"\nResults CSV: {RESULTS_CSV}")
    print(f"Summary JSON: {RESULTS_JSON}")
    print(f"Best model: {BEST_MODEL_PATH}")


# ==================================================
# 9. EXECUTION
# ==================================================

if __name__ == "__main__":
    run_hyperparameter_tuning()
