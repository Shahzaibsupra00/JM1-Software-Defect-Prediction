# Software Defect Prediction Using XGBoost

## Project Overview

This project develops a machine learning model to predict defective software modules using the NASA PROMISE JM1 dataset. It uses static code metrics as input features and an XGBoost classifier to identify whether a software module is defective.

The project investigates baseline performance, hyperparameter optimization, class weighting, model complexity, threshold analysis, and final model evaluation.

## Dataset

- **Dataset:** NASA PROMISE JM1
- **Source:** OpenML
- **OpenML Dataset ID:** 1053
- **Target variable:** `defects`
- **Original records:** 10,885
- **Duplicate records removed:** 1,973
- **Final records:** 8,912
- **Input features:** 21

### Data Split

A stratified 80:20 train-test split was used.

| Partition | Records |
|---|---:|
| Training | 7,129 |
| Testing | 1,783 |

Missing feature values were handled using median imputation fitted on the training data.

## Technologies Used

- Python 3.13.15
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- OpenML
- PyArrow
- Joblib

## Methodology

The project includes the following experiments:

1. Dataset acquisition and exploratory audit.
2. Data cleaning and preprocessing.
3. Baseline XGBoost model.
4. Five-fold stratified cross-validation.
5. Randomized hyperparameter optimization.
6. Class-weighting ablation study.
7. Model complexity ablation study.
8. Classification threshold analysis.
9. Final model training and holdout evaluation.
10. Error analysis and engineering efficiency analysis.

## Final Model Results

The selected tuned XGBoost model achieved the following results on the holdout test set at a classification threshold of 0.50.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7190 |
| Accuracy | 0.7930 |
| Precision | 0.6701 |
| Recall | 0.1617 |
| F1-Score | 0.2605 |
| MCC | 0.2552 |
| Average Precision | 0.4416 |

### Confusion Matrix

| | Predicted Non-Defective | Predicted Defective |
|---|---:|---:|
| Actual Non-Defective | 1,349 | 32 |
| Actual Defective | 337 | 65 |

The results show that the model has relatively high precision but low recall. Therefore, it misses a substantial proportion of defective software modules.

## Project Structure

```text
JM1-Software-Defect-Prediction/
│
├── configs/
├── data/
│   ├── raw/
│   └── splits/
│
├── models/
├── reports/
├── results/
│   ├── metrics/
│   ├── confusion_matrix/
│   ├── roc_curves/
│   ├── precision_recall/
│   ├── cross_validation/
│   ├── tuning/
│   ├── ablation/
│   ├── threshold_analysis/
│   ├── error_analysis/
│   ├── engineering/
│   └── final_visualizations/
│
├── src/
├── requirements.txt
├── requirements-full.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Shahzaibsupra00/JM1-Software-Defect-Prediction.git
cd JM1-Software-Defect-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run project modules from the project root using:

```bash
python -m src.<module_name>
```

For example:

```bash
python -m src.evaluate_final
```

Use the corresponding module names in the `src/` directory for other experiments.

## Important Research Note

The holdout test set was evaluated during the initial baseline phase in Week 1 and again for the final model evaluation in Week 3. It was not used for Week 2 cross-validation, hyperparameter optimization, or threshold selection. The final results should therefore not be described as a first-ever evaluation on an untouched test set.

The published JM1 benchmark included in the report is contextual because its dataset processing and experimental protocol differ from this project.

## Limitations

- The final model has low defective-class recall.
- The evaluation uses one dataset and one train-test split.
- The results have not been externally validated on another software defect dataset.
- Desktop inference measurements do not represent mobile deployment performance.

## Reports and Results

Detailed documentation, experimental reports, evaluation metrics, and visualizations are available in the `reports/` and `results/` directories.

## Academic Project

**Project:** Software Defect Prediction Using XGBoost  
**Dataset:** NASA PROMISE JM1  
**Primary Evaluation Metric:** ROC-AUC  
**Target Variable:** `defects`
