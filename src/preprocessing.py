
"""
JM1 Data Preprocessing and Train/Test Split

- Preserves the original dataset.
- Removes exact duplicate rows.
- Converts the defects target into binary labels.
- Checks invalid and missing feature values.
- Creates a stratified 80:20 split.
- Fits median imputation on training data only.
- Verifies that train and test records do not overlap.
- Saves reproducible outputs and preprocessing metadata.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "jm1_openml_1053.pq"
METADATA_FILE = PROJECT_ROOT / "data" / "raw" / "dataset_metadata.json"

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"

TARGET_COLUMN = "defects"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# TARGET CONVERSION
# --------------------------------------------------

def convert_target(value):
    """Convert supported binary target representations to 0 or 1."""

    if pd.isna(value):
        return np.nan

    if isinstance(value, (bool, np.bool_)):
        return int(value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        if value in (0, 1):
            return int(value)

    normalized = str(value).strip().lower()

    label_mapping = {
        "false": 0,
        "true": 1,
        "0": 0,
        "1": 1,
        "no": 0,
        "yes": 1,
        "non-defective": 0,
        "defective": 1,
        "non defective": 0,
        "clean": 0,
        "buggy": 1
    }

    if normalized in label_mapping:
        return label_mapping[normalized]

    raise ValueError(
        f"Unsupported target label: {value!r}. "
        "Inspect the original target values before proceeding."
    )


# --------------------------------------------------
# MAIN PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess_dataset():

    print("=" * 65)
    print("JM1 DATA PREPROCESSING AND DATA SPLITTING")
    print("=" * 65)

    # Create required directories.
    for directory in [
        SPLITS_DIR,
        PROCESSED_DIR,
        RESULTS_DIR
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. VERIFY INPUT FILES
    # --------------------------------------------------

    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {METADATA_FILE}"
        )

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("openml_dataset_id") != 1053:
        raise ValueError("Unexpected OpenML dataset ID.")

    print("\nInput verification: PASSED")

    # --------------------------------------------------
    # 2. LOAD ORIGINAL DATASET
    # --------------------------------------------------

    print("\nLoading original JM1 dataset...")

    df = pd.read_parquet(DATA_FILE)

    if df.empty:
        raise ValueError("Dataset is empty.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing."
        )

    original_row_count = len(df)
    original_columns = list(df.columns)

    print("Original rows:", original_row_count)
    print("Original columns:", len(original_columns))

    # Track original row positions for leakage verification.
    df["_source_row_id"] = np.arange(len(df))

    # --------------------------------------------------
    # 3. REMOVE EXACT DUPLICATE ROWS
    # --------------------------------------------------

    print("\nChecking exact duplicate records...")

    duplicate_count = int(
        df.duplicated(subset=original_columns).sum()
    )

    df = df.drop_duplicates(
        subset=original_columns,
        keep="first"
    ).copy()

    print("Duplicate rows removed:", duplicate_count)

    # --------------------------------------------------
    # 4. CONVERT TARGET INTO BINARY LABELS
    # --------------------------------------------------

    print("\nConverting target labels...")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(
        convert_target
    )

    missing_target_count = int(
        df[TARGET_COLUMN].isna().sum()
    )

    if missing_target_count > 0:
        print(
            "Rows with missing target removed:",
            missing_target_count
        )

        df = df.dropna(
            subset=[TARGET_COLUMN]
        ).copy()

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    unique_labels = set(df[TARGET_COLUMN].unique())

    if unique_labels != {0, 1}:
        raise ValueError(
            f"Expected both binary classes 0 and 1. "
            f"Found: {unique_labels}"
        )

    print("Target conversion: PASSED")
    print("0 = Non-defective")
    print("1 = Defective")

    print("\nClass distribution before splitting:")
    print(df[TARGET_COLUMN].value_counts().sort_index())

    # --------------------------------------------------
    # 5. SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    feature_columns = [
        column
        for column in original_columns
        if column != TARGET_COLUMN
    ]

    X = df[feature_columns].copy()
    y = df[TARGET_COLUMN].copy()
    source_ids = df["_source_row_id"].copy()

    # --------------------------------------------------
    # 6. CHECK FEATURE VALUES
    # --------------------------------------------------

    print("\nChecking feature values...")

    invalid_feature_values = {}

    for column in feature_columns:

        original_feature = X[column]

        numeric_feature = pd.to_numeric(
            original_feature,
            errors="coerce"
        )

        invalid_mask = (
            original_feature.notna()
            & numeric_feature.isna()
        )

        invalid_count = int(invalid_mask.sum())

        if invalid_count > 0:
            invalid_feature_values[column] = invalid_count

        X[column] = numeric_feature

    if invalid_feature_values:
        raise ValueError(
            "Non-numeric feature values were found. "
            f"Inspect these columns before proceeding: "
            f"{invalid_feature_values}"
        )

    # Convert positive/negative infinity to missing values.
    X = X.replace([np.inf, -np.inf], np.nan)

    missing_before_imputation = int(X.isna().sum().sum())

    # Record negative values for investigation.
    # Do not automatically remove them without domain justification.
    negative_value_counts = {
        column: int((X[column] < 0).sum())
        for column in feature_columns
    }

    negative_value_counts = {
        column: count
        for column, count in negative_value_counts.items()
        if count > 0
    }

    print(
        "Missing feature values before imputation:",
        missing_before_imputation
    )

    print(
        "Features containing negative values:",
        negative_value_counts
    )

    # --------------------------------------------------
    # 7. STRATIFIED TRAIN/TEST SPLIT
    # --------------------------------------------------

    print("\nCreating stratified 80:20 split...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_source_ids,
        test_source_ids
    ) = train_test_split(
        X,
        y,
        source_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # --------------------------------------------------
    # 8. FIT IMPUTER ON TRAINING DATA ONLY
    # --------------------------------------------------

    print("\nFitting median imputer on training data...")

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_array = imputer.fit_transform(X_train)

    # Only transform the test set.
    X_test_array = imputer.transform(X_test)

    X_train_processed = pd.DataFrame(
        X_train_array,
        columns=feature_columns,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_array,
        columns=feature_columns,
        index=X_test.index
    )

    # Confirm no missing values remain.
    if X_train_processed.isna().any().any():
        raise RuntimeError(
            "Missing values remain in training features."
        )

    if X_test_processed.isna().any().any():
        raise RuntimeError(
            "Missing values remain in testing features."
        )

    # --------------------------------------------------
    # 9. VERIFY SPLIT INTEGRITY
    # --------------------------------------------------

    print("\nVerifying train/test split integrity...")

    train_id_set = set(train_source_ids.tolist())
    test_id_set = set(test_source_ids.tolist())

    overlap = train_id_set.intersection(test_id_set)

    if overlap:
        raise RuntimeError(
            f"Data leakage detected: {len(overlap)} "
            "source records appear in both sets."
        )

    if len(X_train_processed) + len(X_test_processed) != len(df):
        raise RuntimeError(
            "Train/test row counts do not match the "
            "preprocessed dataset."
        )

    print("Train/test overlap: 0")
    print("Split integrity: PASSED")

    # --------------------------------------------------
    # 10. SAVE TRAINING AND TESTING DATA
    # --------------------------------------------------

    print("\nSaving processed datasets...")

    train_df = X_train_processed.copy()
    train_df[TARGET_COLUMN] = y_train

    test_df = X_test_processed.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_parquet(
        SPLITS_DIR / "train.parquet",
        index=False
    )

    test_df.to_parquet(
        SPLITS_DIR / "test.parquet",
        index=False
    )

    # Save original source row IDs for reproducibility.
    pd.DataFrame({
        "source_row_id": train_source_ids.to_numpy()
    }).to_csv(
        SPLITS_DIR / "train_source_indices.csv",
        index=False
    )

    pd.DataFrame({
        "source_row_id": test_source_ids.to_numpy()
    }).to_csv(
        SPLITS_DIR / "test_source_indices.csv",
        index=False
    )

    # Save the fitted imputer for future inference.
    joblib.dump(
        imputer,
        PROCESSED_DIR / "median_imputer.joblib"
    )

    # --------------------------------------------------
    # 11. SAVE PREPROCESSING SUMMARY
    # --------------------------------------------------

    train_distribution = {
        str(key): int(value)
        for key, value in y_train.value_counts().sort_index().items()
    }

    test_distribution = {
        str(key): int(value)
        for key, value in y_test.value_counts().sort_index().items()
    }

    summary = {
        "dataset": "NASA PROMISE JM1",
        "openml_dataset_id": 1053,
        "target_column": TARGET_COLUMN,
        "target_encoding": {
            "0": "Non-defective",
            "1": "Defective"
        },
        "original_rows": original_row_count,
        "duplicate_rows_removed": duplicate_count,
        "missing_target_rows_removed": missing_target_count,
        "rows_after_cleaning": len(df),
        "number_of_features": len(feature_columns),
        "feature_columns": feature_columns,
        "missing_feature_values_before_imputation": (
            missing_before_imputation
        ),
        "negative_feature_value_counts": negative_value_counts,
        "split_method": "Stratified train_test_split",
        "training_percentage": 80,
        "testing_percentage": 20,
        "random_state": RANDOM_STATE,
        "train_rows": len(X_train_processed),
        "test_rows": len(X_test_processed),
        "train_class_distribution": train_distribution,
        "test_class_distribution": test_distribution,
        "imputation_strategy": "Median",
        "imputer_fitted_on": "Training data only",
        "train_test_overlap": len(overlap)
    }

    with open(
        RESULTS_DIR / "preprocessing_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------
    # 12. FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("PREPROCESSING AND SPLITTING COMPLETED")
    print("=" * 65)

    print("Original rows:", original_row_count)
    print("Duplicate rows removed:", duplicate_count)
    print("Missing target rows removed:", missing_target_count)
    print("Rows after cleaning:", len(df))
    print("Number of features:", len(feature_columns))

    print("\nTraining rows:", len(X_train_processed))
    print("Testing rows:", len(X_test_processed))

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    print("\nTrain/test overlap:", len(overlap))
    print("Imputation: Median")
    print("Imputer fitted on training data only.")

    print("\nGenerated files:")
    print("- data/splits/train.parquet")
    print("- data/splits/test.parquet")
    print("- data/splits/train_source_indices.csv")
    print("- data/splits/test_source_indices.csv")
    print("- data/processed/median_imputer.joblib")
    print("- results/metrics/preprocessing_summary.json")

    print("\nOriginal dataset remains unchanged.")
    print("=" * 65)


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    preprocess_dataset()
