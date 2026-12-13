
"""
JM1 Dataset Inspection and Statistical Audit

This script:
1. Loads the original JM1 Parquet dataset.
2. Verifies the dataset schema and target.
3. Inspects missing values and duplicate records.
4. Identifies constant features.
5. Calculates descriptive statistics.
6. Examines the target class distribution.
7. Saves audit reports without modifying the dataset.
"""

import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT / "data" / "raw" / "jm1_openml_1053.pq"
)

METADATA_FILE = (
    PROJECT_ROOT / "data" / "raw" / "dataset_metadata.json"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"

EXPECTED_DATASET_ID = 1053
EXPECTED_TARGET = "defects"


# --------------------------------------------------
# DATASET AUDIT
# --------------------------------------------------

def audit_dataset():

    print("=" * 60)
    print("JM1 DATASET INSPECTION AND STATISTICAL AUDIT")
    print("=" * 60)

    # Create output directory.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. VERIFY INPUT FILES
    # --------------------------------------------------

    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_FILE}"
        )

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset metadata not found: {METADATA_FILE}"
        )

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("openml_dataset_id") != EXPECTED_DATASET_ID:
        raise ValueError("OpenML dataset ID verification failed.")

    if metadata.get("dataset_target") != EXPECTED_TARGET:
        raise ValueError("Dataset target verification failed.")

    print("\nInput file verification: PASSED")

    # --------------------------------------------------
    # 2. LOAD DATASET
    # --------------------------------------------------

    print("\nLoading JM1 dataset...")

    df = pd.read_parquet(DATA_FILE)

    if df.empty:
        raise ValueError("The dataset contains no records.")

    print("Dataset loaded successfully.")

    # --------------------------------------------------
    # 3. VERIFY DATASET STRUCTURE
    # --------------------------------------------------

    print("\nDATASET STRUCTURE")
    print("-" * 40)

    number_of_rows, number_of_columns = df.shape

    print("Number of rows:", number_of_rows)
    print("Number of columns:", number_of_columns)
    print("Column names:")
    
    for column in df.columns:
        print(" -", column)

    if EXPECTED_TARGET not in df.columns:
        raise ValueError(
            f"Target column '{EXPECTED_TARGET}' "
            "does not exist in the dataset."
        )

    print("\nTarget column verification: PASSED")

    # --------------------------------------------------
    # 4. INSPECT DATA TYPES
    # --------------------------------------------------

    print("\nDATA TYPES")
    print("-" * 40)

    data_types = pd.DataFrame({
        "column": df.columns,
        "data_type": [
            str(dtype) for dtype in df.dtypes
        ]
    })

    print(data_types.to_string(index=False))

    data_types.to_csv(
        RESULTS_DIR / "data_types.csv",
        index=False
    )

    # --------------------------------------------------
    # 5. CHECK MISSING VALUES
    # --------------------------------------------------

    print("\nMISSING VALUE ANALYSIS")
    print("-" * 40)

    missing_values = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isnull().sum().values,
        "missing_percentage": (
            df.isnull().mean().values * 100
        )
    })

    missing_values = missing_values.sort_values(
        by="missing_count",
        ascending=False
    )

    print(missing_values.to_string(index=False))

    total_missing = int(df.isnull().sum().sum())

    missing_values.to_csv(
        RESULTS_DIR / "missing_values.csv",
        index=False
    )

    # --------------------------------------------------
    # 6. CHECK DUPLICATE RECORDS
    # --------------------------------------------------

    print("\nDUPLICATE RECORD ANALYSIS")
    print("-" * 40)

    duplicate_count = int(df.duplicated().sum())

    print("Duplicate rows:", duplicate_count)

    # --------------------------------------------------
    # 7. IDENTIFY CONSTANT FEATURES
    # --------------------------------------------------

    print("\nCONSTANT FEATURE ANALYSIS")
    print("-" * 40)

    constant_features = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    print("Constant columns:", constant_features)

    # --------------------------------------------------
    # 8. DESCRIPTIVE STATISTICS
    # --------------------------------------------------

    print("\nDESCRIPTIVE STATISTICS")
    print("-" * 40)

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        descriptive_statistics = numeric_df.describe().transpose()

        print(descriptive_statistics.to_string())

        descriptive_statistics.to_csv(
            RESULTS_DIR / "descriptive_statistics.csv"
        )

    else:
        descriptive_statistics = pd.DataFrame()
        print("No numeric columns found.")

    # --------------------------------------------------
    # 9. TARGET CLASS DISTRIBUTION
    # --------------------------------------------------

    print("\nTARGET CLASS DISTRIBUTION")
    print("-" * 40)

    target_counts = df[EXPECTED_TARGET].value_counts(
        dropna=False
    )

    target_percentages = (
        df[EXPECTED_TARGET]
        .value_counts(normalize=True, dropna=False)
        * 100
    )

    class_distribution = pd.DataFrame({
        "class": [
            str(value) for value in target_counts.index
        ],
        "count": target_counts.values,
        "percentage": [
            target_percentages.loc[value]
            for value in target_counts.index
        ]
    })

    print(class_distribution.to_string(index=False))

    class_distribution.to_csv(
        RESULTS_DIR / "class_distribution.csv",
        index=False
    )

    # --------------------------------------------------
    # 10. SAVE AUDIT SUMMARY
    # --------------------------------------------------

    audit_summary = {
        "dataset_name": metadata.get("dataset_name"),
        "openml_dataset_id": EXPECTED_DATASET_ID,
        "dataset_version": metadata.get("dataset_version"),
        "target_column": EXPECTED_TARGET,
        "dataset_file": DATA_FILE.name,
        "number_of_rows": int(number_of_rows),
        "number_of_columns": int(number_of_columns),
        "number_of_features": int(
            number_of_columns - 1
        ),
        "target_missing_values": int(
            df[EXPECTED_TARGET].isnull().sum()
        ),
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_count,
        "constant_features": constant_features,
        "feature_names": [
            column
            for column in df.columns
            if column != EXPECTED_TARGET
        ],
        "target_class_distribution": {
            str(key): int(value)
            for key, value in target_counts.items()
        }
    }

    summary_file = RESULTS_DIR / "dataset_audit.json"

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            audit_summary,
            file,
            indent=4,
            default=str
        )

    # --------------------------------------------------
    # 11. FINAL AUDIT REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET AUDIT COMPLETED")
    print("=" * 60)

    print("Dataset rows:", number_of_rows)
    print("Dataset columns:", number_of_columns)
    print("Total missing values:", total_missing)
    print("Duplicate rows:", duplicate_count)
    print("Constant features:", len(constant_features))

    print("\nGenerated reports:")

    for report in sorted(RESULTS_DIR.iterdir()):
        if report.is_file():
            print(" -", report.name)

    print("\nOriginal dataset has not been modified.")
    print("=" * 60)


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    audit_dataset()
