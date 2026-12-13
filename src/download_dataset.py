
"""
NASA PROMISE JM1 Dataset Acquisition

Downloads JM1 from OpenML (Dataset ID: 1053, Version: 1),
preserves the downloaded Parquet file, verifies the target,
checks dataset readability, and records acquisition metadata.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import openml


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATASET_ID = 1053
DATASET_VERSION = 1
EXPECTED_DATASET_NAME = "jm1"
EXPECTED_TARGET = "defects"

OUTPUT_FILE = RAW_DATA_DIR / "jm1_openml_1053.pq"
METADATA_FILE = RAW_DATA_DIR / "dataset_metadata.json"


# --------------------------------------------------
# DATASET ACQUISITION
# --------------------------------------------------

def acquire_dataset():

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("NASA PROMISE JM1 DATASET ACQUISITION")
    print("=" * 55)

    print("\nOpenML version:", openml.__version__)
    print("Requested dataset ID:", DATASET_ID)
    print("Requested version:", DATASET_VERSION)

    # Retrieve dataset and download its data.
    print("\nConnecting to OpenML...")

    dataset = openml.datasets.get_dataset(
        DATASET_ID,
        download_data=True,
        version=DATASET_VERSION
    )

    # --------------------------------------------------
    # VERIFY DATASET IDENTITY
    # --------------------------------------------------

    print("\nDataset information:")
    print("Name:", dataset.name)
    print("ID:", dataset.dataset_id)
    print("Version:", dataset.version)
    print("Target:", dataset.default_target_attribute)

    if int(dataset.dataset_id) != DATASET_ID:
        raise ValueError(
            "Dataset ID does not match the requested ID."
        )

    if dataset.name.lower() != EXPECTED_DATASET_NAME:
        raise ValueError(
            f"Expected dataset '{EXPECTED_DATASET_NAME}', "
            f"but received '{dataset.name}'."
        )

    if int(dataset.version) != DATASET_VERSION:
        raise ValueError(
            "Dataset version does not match the requested version."
        )

    target_attribute = dataset.default_target_attribute

    if isinstance(target_attribute, str):
        available_targets = [
            item.strip()
            for item in target_attribute.split(",")
        ]
    elif isinstance(target_attribute, (list, tuple)):
        available_targets = list(target_attribute)
    else:
        available_targets = []

    if EXPECTED_TARGET not in available_targets:
        raise ValueError(
            f"Expected target '{EXPECTED_TARGET}', "
            f"but OpenML reports '{target_attribute}'."
        )

    # --------------------------------------------------
    # PRESERVE DOWNLOADED PARQUET FILE
    # --------------------------------------------------

    print("\nChecking downloaded Parquet file...")

    original_path = dataset.parquet_file

    if not original_path:
        raise FileNotFoundError(
            "OpenML did not provide a Parquet file path."
        )

    original_path = Path(original_path)

    if not original_path.is_file():
        raise FileNotFoundError(
            f"Downloaded dataset file not found: {original_path}"
        )

    print("OpenML cache file:", original_path)

    print("\nCopying dataset into project...")

    if original_path.resolve() != OUTPUT_FILE.resolve():
        shutil.copy2(original_path, OUTPUT_FILE)

    if not OUTPUT_FILE.exists():
        raise FileNotFoundError(
            "Dataset file was not copied successfully."
        )

    file_size = OUTPUT_FILE.stat().st_size

    if file_size == 0:
        raise RuntimeError("Downloaded dataset file is empty.")

    print("Saved dataset:", OUTPUT_FILE)
    print("File size:", file_size, "bytes")

    # --------------------------------------------------
    # VERIFY DATASET READABILITY
    # --------------------------------------------------

    print("\nReading dataset through OpenML...")

    X, y, categorical, feature_names = dataset.get_data(
        target=EXPECTED_TARGET
    )

    if y is None:
        raise ValueError("Target column was not returned.")

    if len(X) != len(y):
        raise ValueError(
            "Feature and target row counts do not match."
        )

    if EXPECTED_TARGET not in available_targets:
        raise ValueError("Expected target verification failed.")

    if len(X) == 0:
        raise ValueError("Dataset contains no records.")

    # --------------------------------------------------
    # RECORD DATASET METADATA
    # --------------------------------------------------

    metadata = {
        "dataset_name": dataset.name,
        "openml_dataset_id": DATASET_ID,
        "dataset_version": DATASET_VERSION,
        "dataset_target": EXPECTED_TARGET,
        "dataset_format": "Parquet",
        "source": "OpenML",
        "source_url": (
            f"https://www.openml.org/d/{DATASET_ID}"
        ),
        "downloaded_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "original_filename": OUTPUT_FILE.name,
        "file_size_bytes": file_size,
        "openml_md5_checksum": dataset.md5_checksum,
        "number_of_rows": len(X),
        "number_of_features": len(feature_names),
        "feature_names": list(feature_names),
        "categorical_features": (
            list(categorical) if categorical is not None else []
        )
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("DATASET ACQUISITION SUCCESSFUL")
    print("=" * 55)

    print("Dataset:", dataset.name)
    print("OpenML ID:", DATASET_ID)
    print("Version:", DATASET_VERSION)
    print("Target:", EXPECTED_TARGET)
    print("Rows:", len(X))
    print("Features:", len(feature_names))
    print("Format: Parquet")
    print("File size:", file_size, "bytes")

    print("\nDataset file:", OUTPUT_FILE)
    print("Metadata file:", METADATA_FILE)

    print("\nWeek 1 Step 5 acquisition completed.")
    print("=" * 55)


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    acquire_dataset()
