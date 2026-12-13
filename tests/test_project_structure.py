import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestProjectStructure(unittest.TestCase):

    def test_required_directories(self):
        directories = [
            "data/raw",
            "data/processed",
            "data/splits",
            "notebooks",
            "src",
            "configs",
            "models",
            "results/metrics",
            "results/plots",
            "results/confusion_matrix",
            "results/roc_curves",
            "results/logs",
            "reports",
            "tests"
        ]

        for directory in directories:
            with self.subTest(directory=directory):
                self.assertTrue(
                    (PROJECT_ROOT / directory).is_dir()
                )

    def test_required_files(self):
        files = [
            "requirements.txt",
            "README.md",
            ".gitignore",
            "configs/baseline_config.json",
            "src/data_loader.py",
            "src/data_audit.py",
            "src/preprocessing.py",
            "src/data_split.py",
            "src/train.py",
            "src/tuning.py",
            "src/ablation.py",
            "src/evaluate.py",
            "src/visualization.py"
        ]

        for file in files:
            with self.subTest(file=file):
                self.assertTrue(
                    (PROJECT_ROOT / file).is_file()
                )

    def test_baseline_configuration(self):
        config_path = (
            PROJECT_ROOT / "configs/baseline_config.json"
        )

        with open(config_path, encoding="utf-8-sig") as file:
            config = json.load(file)

        parameters = config["model_parameters"]

        self.assertEqual(parameters["n_estimators"], 200)
        self.assertEqual(parameters["max_depth"], 4)
        self.assertEqual(parameters["learning_rate"], 0.05)
        self.assertEqual(parameters["random_state"], 42)

        self.assertEqual(
            config["evaluation"]["primary_metric"],
            "roc_auc"
        )

    def test_requirements_file(self):
        requirements = PROJECT_ROOT / "requirements.txt"
        self.assertTrue(requirements.is_file())
        self.assertGreater(requirements.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
