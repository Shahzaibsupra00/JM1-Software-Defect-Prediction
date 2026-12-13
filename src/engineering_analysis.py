
import json
import time
import platform
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "final_xgboost_pipeline.joblib"
TRAINING_SUMMARY_PATH = (
    PROJECT_ROOT / "results" / "metrics" / "final_training_summary.json"
)
TEST_PATH = PROJECT_ROOT / "data" / "splits" / "test.parquet"

OUTPUT_DIR = PROJECT_ROOT / "results" / "engineering"
OUTPUT_PATH = OUTPUT_DIR / "engineering_efficiency_summary.json"

WARMUP_RUNS = 5
BENCHMARK_RUNS = 30


def get_package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "Not installed"


def main():
    print("=" * 65)
    print("WEEK 3 - ENGINEERING AND EFFICIENCY ANALYSIS")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Verify required files
    for path in [MODEL_PATH, TRAINING_SUMMARY_PATH, TEST_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    # Load previous training summary
    with open(TRAINING_SUMMARY_PATH, "r", encoding="utf-8") as file:
        training_summary = json.load(file)

    # Measure model size
    model_size_bytes = MODEL_PATH.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)

    # Load model
    model = joblib.load(MODEL_PATH)

    # Load test features only for inference benchmarking
    test_df = pd.read_parquet(TEST_PATH)
    target_column = "defects"

    if target_column not in test_df.columns:
        raise ValueError("Target column 'defects' not found.")

    X_test = test_df.drop(columns=[target_column])

    if len(X_test) == 0:
        raise ValueError("Test dataset is empty.")

    print(f"\nTest records: {len(X_test)}")
    print(f"Number of features: {X_test.shape[1]}")
    print(f"Model size: {model_size_mb:.4f} MB")

    # Warm-up runs, excluded from benchmark
    print(f"\nPerforming {WARMUP_RUNS} warm-up runs...")

    for _ in range(WARMUP_RUNS):
        model.predict_proba(X_test)

    # Benchmark full-batch inference
    print(f"Running {BENCHMARK_RUNS} benchmark iterations...")

    durations = []

    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        model.predict_proba(X_test)
        elapsed = time.perf_counter() - start
        durations.append(elapsed)

    average_batch_time = sum(durations) / len(durations)
    best_batch_time = min(durations)
    worst_batch_time = max(durations)

    average_latency_ms = (
        average_batch_time / len(X_test)
    ) * 1000

    throughput = len(X_test) / average_batch_time

    # Collect environment versions
    environment = {
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "pandas_version": get_package_version("pandas"),
        "scikit_learn_version": get_package_version("scikit-learn"),
        "xgboost_version": get_package_version("xgboost"),
        "joblib_version": get_package_version("joblib")
    }

    # Final engineering summary
    results = {
        "project": "NASA PROMISE JM1 Software Defect Prediction",
        "model": "Final Tuned XGBoost",
        "training": {
            "training_samples": training_summary["training_samples"],
            "training_time_seconds": training_summary[
                "training_time_seconds"
            ]
        },
        "model_storage": {
            "file": "models/final_xgboost_pipeline.joblib",
            "size_bytes": int(model_size_bytes),
            "size_mb": round(model_size_mb, 6)
        },
        "inference": {
            "test_samples_per_batch": int(len(X_test)),
            "number_of_features": int(X_test.shape[1]),
            "warmup_runs": WARMUP_RUNS,
            "benchmark_runs": BENCHMARK_RUNS,
            "average_batch_time_seconds": average_batch_time,
            "best_batch_time_seconds": best_batch_time,
            "worst_batch_time_seconds": worst_batch_time,
            "average_latency_ms_per_record": average_latency_ms,
            "throughput_records_per_second": throughput
        },
        "environment": environment,
        "benchmark_note": (
            "Inference was benchmarked on the full holdout feature matrix "
            "after warm-up. Timing excludes model loading and data loading. "
            "Results depend on the hardware and software environment."
        )
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display results
    print("\n" + "=" * 65)
    print("ENGINEERING EFFICIENCY RESULTS")
    print("=" * 65)

    print(
        "Training time:",
        training_summary["training_time_seconds"],
        "seconds"
    )
    print(f"Model size: {model_size_mb:.4f} MB")
    print(f"Average batch inference: {average_batch_time:.6f} seconds")
    print(f"Average latency per record: {average_latency_ms:.6f} ms")
    print(f"Throughput: {throughput:.2f} records/second")
    print(f"Best batch time: {best_batch_time:.6f} seconds")
    print(f"Worst batch time: {worst_batch_time:.6f} seconds")

    print("\nEnvironment:")
    for key, value in environment.items():
        print(f"{key}: {value}")

    print("\nSaved report:", OUTPUT_PATH)
    print("\nEngineering analysis completed successfully.")


if __name__ == "__main__":
    main()
