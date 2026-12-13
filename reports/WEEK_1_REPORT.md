# Week 1 Report — NASA PROMISE JM1 Software Defect Prediction

| Field | Details |
|---|---|
| **Project** | Software Defect Prediction on NASA PROMISE JM1 |
| **Submitted by** | Shahzaib Hassan |
| **Roll Number** | 23011598-001 |
| **Section** | 7th A (Morning) |
| **Project Type** | Individual |
| **Course** | Machine Learning Semester Project |
| **Project Dataset** | NASA PROMISE JM1 |
| **Dataset Source** | OpenML |
| **Model** | XGBoost Classifier |
| **Primary Evaluation Metric** | ROC-AUC |
| **Target Variable** | `defects` |
| **Milestone** | `Week 1 — Proposal, Dataset & Baseline (deadline: Thursday, December 3, 2026, 10:00 PM)` |

---

## 1. Introduction

Software defect prediction is an important application of machine learning in software engineering. Software projects may contain many modules, and manually reviewing or testing every module can require considerable time and resources.

The objective of this project is to develop a supervised machine learning model that predicts whether a software module is defective or non-defective using static software code metrics.

The project uses the NASA PROMISE JM1 dataset and an XGBoost classifier to perform binary classification.

The predicted results can help software teams prioritize modules for additional testing and code review. The model is intended to support software quality assurance rather than replace manual testing.

## 2. Problem Statement

The project addresses the following problem:

**Can static software code metrics be used to predict whether a software module contains defects?**

This problem is formulated as supervised binary classification.

The target variable is `defects`, with the following label encoding:

| Label | Meaning |
|---|---|
| 0 | Non-defective |
| 1 | Defective |

The model learns patterns from software metrics and predicts the probability that a module belongs to the defective class.

## 3. Dataset Description

The NASA PROMISE JM1 dataset was obtained from OpenML.

### 3.1 Dataset Information

| Attribute | Actual Value |
|---|---|
| Dataset Name | JM1 |
| Dataset Source | OpenML |
| OpenML Dataset ID | 1053 |
| Dataset Version | 1 |
| File Name | `jm1_openml_1053.pq` |
| File Format | Parquet |
| Original Rows | 10,885 |
| Total Columns | 22 |
| Feature Columns | 21 |
| Target Column | `defects` |
| Missing Target Values | 0 |
| Total Missing Values | 25 |
| Duplicate Rows | 1,973 |
| Constant Features | 0 |

### 3.2 Dataset Features

The dataset contains 21 static software metrics:

1. `loc`
2. `v(g)`
3. `ev(g)`
4. `iv(g)`
5. `n`
6. `v`
7. `l`
8. `d`
9. `i`
10. `e`
11. `b`
12. `t`
13. `lOCode`
14. `lOComment`
15. `lOBlank`
16. `locCodeAndComment`
17. `uniq_Op`
18. `uniq_Opnd`
19. `total_Op`
20. `total_Opnd`
21. `branchCount`

These attributes represent different characteristics of software modules, including size, complexity, operators, operands, and code structure.

### 3.3 Original Class Distribution

The original dataset contained the following target distribution:

| Class | Samples | Percentage |
|---|---:|---:|
| Non-defective | 8,779 | 80.66% |
| Defective | 2,106 | 19.34% |
| **Total** | **10,885** | **100%** |

The dataset is imbalanced because non-defective modules significantly outnumber defective modules.

This class imbalance is important when interpreting classification results, particularly recall and F1-score.

## 4. Data Preprocessing

Data preprocessing was performed before model training to improve data quality and establish a reproducible experimental pipeline.

### 4.1 Duplicate Removal

The original dataset contained 1,973 exact duplicate rows.

These duplicate records were identified and removed, keeping the first occurrence of each unique record.

### 4.2 Target Encoding

The original target labels were converted into binary numerical values:

- `False` → 0 (Non-defective)
- `True` → 1 (Defective)

There were no missing target values.

### 4.3 Missing Values

The original dataset contained 25 missing feature values.

Median imputation was selected to handle missing numerical feature values.

The imputer was fitted using the training data only and subsequently applied to the test data to prevent data leakage.

### 4.4 Feature Validation

Feature columns were converted into numeric format.

Infinite values were handled as missing values during preprocessing.

No negative feature values were reported by the preprocessing audit.

### 4.5 Dataset After Cleaning

| Attribute | Result |
|---|---:|
| Original Rows | 10,885 |
| Duplicate Rows Removed | 1,973 |
| Missing Target Rows Removed | 0 |
| Rows After Cleaning | 8,912 |
| Number of Features | 21 |
| Missing Feature Values Before Imputation | 25 |

### 4.6 Train-Test Split

The cleaned dataset was divided into training and testing subsets using stratified sampling.

The split was performed using:

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Split method: Stratified `train_test_split`

The actual split distribution was:

| Dataset | Non-defective | Defective | Total |
|---|---:|---:|---:|
| Training | 5,524 | 1,605 | 7,129 |
| Testing | 1,381 | 402 | 1,783 |
| **Total** | **6,905** | **2,007** | **8,912** |

### 4.7 Data Leakage Verification

The source row indices of the training and testing datasets were compared.

| Verification | Result |
|---|---:|
| Training Rows | 7,129 |
| Testing Rows | 1,783 |
| Overlapping Source Indices | 0 |

No overlapping source row indices were found between the training and testing datasets.

Therefore, the split verification reported zero train-test overlap.

## 5. Selected Machine Learning Model

The selected model for this project is the **Extreme Gradient Boosting (XGBoost) Classifier**.

XGBoost is an ensemble learning algorithm based on gradient-boosted decision trees. It builds multiple decision trees sequentially, with each new tree helping improve the predictions of the existing ensemble.

XGBoost was selected because it is suitable for structured tabular datasets and can model nonlinear relationships between software metrics and defect labels.

The model was implemented using the Python XGBoost library.

### 5.1 Baseline Model Configuration

The initial baseline was trained using the following fixed parameters:

| Parameter | Value |
|---|---:|
| Model | XGBClassifier |
| Number of Estimators | 200 |
| Maximum Tree Depth | 4 |
| Learning Rate | 0.05 |
| Subsample | 0.8 |
| Column Subsample | 0.8 |
| Evaluation Metric | Log Loss |
| Random State | 42 |
| Objective | `binary:logistic` |
| Class Weighting | Not Applied |

Class weighting was deliberately not applied in the initial baseline. It is reserved for controlled experiments in Week 2.

### 5.2 Baseline Training Results

The model was trained using the training dataset only.

| Attribute | Result |
|---|---|
| Training Dataset | `data/splits/train.parquet` |
| Training Samples | 7,129 |
| Features | 21 |
| Non-defective Samples | 5,524 |
| Defective Samples | 1,605 |
| Training Time | 1.0372 seconds |
| Training Status | Successful |
| Test Dataset Used During Training | No |

The trained model was saved at:

`models/xgboost_baseline.json`

## 6. Model Evaluation

After successful training, the saved baseline model was evaluated using the held-out test dataset.

The model was not retrained or tuned during this evaluation.

The classification threshold was fixed at 0.5.

### 6.1 Evaluation Configuration

| Attribute | Value |
|---|---|
| Evaluation Dataset | Held-out test set |
| Test Samples | 1,783 |
| Number of Features | 21 |
| Classification Threshold | 0.5 |
| Primary Metric | ROC-AUC |
| Training During Evaluation | No |
| Hyperparameter Tuning During Evaluation | No |
| Evaluation Time | 0.0889 seconds |

### 6.2 Evaluation Metrics

The following results were obtained from the held-out test dataset:

| Metric | Actual Score |
|---|---:|
| ROC-AUC | **0.7195** |
| Accuracy | 0.7908 |
| Precision | 0.6465 |
| Recall | 0.1592 |
| F1-score | 0.2555 |
| Matthews Correlation Coefficient | 0.2443 |

The primary evaluation metric is ROC-AUC, which measures how well the model distinguishes defective modules from non-defective modules across different classification thresholds.

ROC-AUC is calculated as the area under the Receiver Operating Characteristic curve, which plots the True Positive Rate against the False Positive Rate.

The model achieved a ROC-AUC of approximately 0.7195.

### 6.3 Confusion Matrix

The confusion matrix obtained from the test dataset is:

| Actual / Predicted | Non-defective (0) | Defective (1) |
|---|---:|---:|
| Non-defective (0) | 1,346 | 35 |
| Defective (1) | 338 | 64 |

The four confusion matrix values are:

- True Negative (TN): 1,346
- False Positive (FP): 35
- False Negative (FN): 338
- True Positive (TP): 64

The model correctly classified 1,346 non-defective modules and 64 defective modules.

However, it failed to identify 338 defective modules, which is reflected in its relatively low defective-class recall.

### 6.4 Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Non-defective | 0.7993 | 0.9747 | 0.8783 | 1,381 |
| Defective | 0.6465 | 0.1592 | 0.2555 | 402 |
| Macro Average | 0.7229 | 0.5669 | 0.5669 | 1,783 |
| Weighted Average | 0.7648 | 0.7908 | 0.7379 | 1,783 |

### 6.5 ROC Curve

The Receiver Operating Characteristic (ROC) curve was generated using the predicted probabilities of the defective class.

The ROC-AUC score was:

**ROC-AUC = 0.7195**

The ROC curve is saved at:

`results/roc_curves/baseline_roc_curve.png`

The ROC curve data is saved at:

`results/roc_curves/baseline_roc_data.csv`

**Figure 1: ROC Curve of XGBoost Baseline**

![ROC Curve - XGBoost Baseline](../results/roc_curves/baseline_roc_curve.png)

### 6.6 Confusion Matrix Visualization

The confusion matrix visualization is saved at:

`results/confusion_matrix/baseline_confusion_matrix.png`

The corresponding numerical confusion matrix is saved at:

`results/confusion_matrix/baseline_confusion_matrix.csv`

**Figure 2: Confusion Matrix of XGBoost Baseline**

![Confusion Matrix - XGBoost Baseline](../results/confusion_matrix/baseline_confusion_matrix.png)

## 7. Results and Discussion

The initial XGBoost baseline achieved a ROC-AUC of 0.7195 on the held-out test dataset.

The accuracy was approximately 79.08%. However, accuracy alone does not fully represent model performance because the JM1 dataset contains more non-defective modules than defective modules.

The model achieved a precision of approximately 64.65% for the defective class, meaning that a proportion of its positive predictions were correct.

However, defective-class recall was approximately 15.92%. This indicates that the baseline identified only a relatively small proportion of the actual defective modules.

The confusion matrix shows that 338 defective modules were incorrectly classified as non-defective, while 64 defective modules were correctly identified.

These results demonstrate that the baseline model has room for improvement, particularly in identifying defective software modules.

The results also highlight why ROC-AUC, precision, recall, F1-score, and MCC are important when evaluating a classifier on an imbalanced dataset.

Potential improvements will be investigated in Week 2 through controlled experiments, including hyperparameter optimization and class-weighting experiments. The current baseline results will remain the reference point for those experiments.

## 8. Experimental Fairness and Reproducibility

The following experimental rules were followed:

1. The original dataset was preserved in the raw data directory.
2. Exact duplicate rows were identified and removed.
3. Target labels were converted into binary numerical values.
4. The dataset was split using stratified 80:20 sampling.
5. Random state was fixed at 42.
6. The median imputer was fitted on training data only.
7. Training and testing source indices were checked for overlap.
8. The baseline model was trained using training data only.
9. The test dataset was not used during model training.
10. No hyperparameter tuning was performed in the baseline experiment.
11. The classification threshold remained fixed at 0.5.
12. The held-out test dataset was used for baseline evaluation.

These procedures establish a reproducible baseline for subsequent experiments.

## 9. Project Artifacts

The following project files and outputs were generated during Week 1:

| Component | File / Directory |
|---|---|
| Raw Dataset | `data/raw/jm1_openml_1053.pq` |
| Dataset Metadata | `data/raw/dataset_metadata.json` |
| Dataset Audit | `results/metrics/dataset_audit.json` |
| Data Types | `results/metrics/data_types.csv` |
| Missing Values | `results/metrics/missing_values.csv` |
| Descriptive Statistics | `results/metrics/descriptive_statistics.csv` |
| Class Distribution | `results/metrics/class_distribution.csv` |
| Preprocessing Summary | `results/metrics/preprocessing_summary.json` |
| Training Dataset | `data/splits/train.parquet` |
| Testing Dataset | `data/splits/test.parquet` |
| Median Imputer | `data/processed/median_imputer.joblib` |
| Trained XGBoost Model | `models/xgboost_baseline.json` |
| Training Report | `results/metrics/baseline_training.json` |
| Evaluation Report | `results/metrics/baseline_evaluation.json` |
| Test Predictions | `results/metrics/baseline_test_predictions.csv` |
| Confusion Matrix | `results/confusion_matrix/baseline_confusion_matrix.csv` |
| Confusion Matrix Plot | `results/confusion_matrix/baseline_confusion_matrix.png` |
| ROC Curve Data | `results/roc_curves/baseline_roc_data.csv` |
| ROC Curve Plot | `results/roc_curves/baseline_roc_curve.png` |

## 10. State-of-the-Art (SOTA) Literature Audit

A literature review was conducted to identify published research evaluating software defect prediction on the NASA PROMISE JM1 dataset.

### 10.1 Selected Research Publication

**Paper Title:** A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction

**Authors:** Arvind Kumar Gangwar, Sandeep Kumar, and Alok Mishra

**Publication Year:** 2021

**Journal:** Applied Sciences, Volume 11, Issue 14, Article 6663

**Publication Date:** 20 July 2021

**DOI:** https://doi.org/10.3390/app11146663

### 10.2 Published Benchmark Result

The selected publication evaluates paired Naive Bayes and Random Forest learners on the JM1 software defect dataset.

According to Table 5 of the publication, the paired Random Forest model (PL-RF) achieved a ROC-AUC score of **0.8716** for the JM1 dataset at a window size of 100 samples.

The paper also reports a base Random Forest ROC-AUC of 0.8356 for the same window-size setting.

These values are reported results from the publication's experimental setup. They should be treated as literature benchmarks rather than guaranteed results under this project's experimental conditions.

### 10.3 Evaluation Metric

The primary metric reported in the selected publication is the Area Under the Receiver Operating Characteristic Curve (ROC-AUC).

ROC-AUC measures the ability of a classifier to distinguish between positive and negative classes across different classification thresholds.

The ROC curve uses:

- True Positive Rate (TPR) = TP / (TP + FN)
- False Positive Rate (FPR) = FP / (FP + TN)

The area under this curve represents the ROC-AUC score.

### 10.4 Comparison with the Project Baseline

| Model | Dataset | ROC-AUC |
|---|---|---:|
| Published Paired Random Forest (PL-RF) | JM1 | 0.8716 |
| Project XGBoost Baseline | JM1 | 0.7195 |

The published PL-RF result is higher than the project's initial XGBoost baseline. However, this numerical difference does not establish that one model is definitively better because the experimental protocols and dataset versions are not identical.

### 10.5 Experimental Protocol Differences

The published research and this project use different experimental procedures.

The published paper reports 9,593 JM1 modules and uses a window-based concept-drift detection and adaptation approach with paired learners.

This project uses the OpenML JM1 dataset version 1, containing 10,885 original records. After removing 1,973 exact duplicate records, 8,912 records were used for model development.

The project uses a stratified 80:20 train-test split, median imputation fitted on training data only, and an initial XGBoost classifier evaluated on a held-out test set.

Therefore, the published ROC-AUC score of 0.8716 is treated as a literature reference rather than a directly comparable result or a guaranteed performance target.

### 10.6 Literature Audit Conclusion

The reviewed publication demonstrates that paired Random Forest learning achieved a reported ROC-AUC of 0.8716 on a JM1 dataset under its window-based experimental protocol.

The initial XGBoost baseline developed in this project achieved a ROC-AUC of 0.7195.

The difference in results may be influenced by dataset version, data preparation, learning strategy, and evaluation protocol. A fair comparison requires consistent experimental conditions.

The published result will be retained as a reference for the project's subsequent research and performance analysis. This review represents a selected literature benchmark and does not claim to establish an exhaustive state-of-the-art ranking.

**Reference:**

Gangwar, A. K., Kumar, S., & Mishra, A. (2021). A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction. *Applied Sciences, 11*(14), 6663.

https://doi.org/10.3390/app11146663

## 11. Week 1 Conclusion

During Week 1, the NASA PROMISE JM1 dataset was acquired, audited, cleaned, and prepared for machine learning experimentation.

A stratified training and testing split was created, and data leakage checks confirmed zero overlap between the two subsets. A median imputer was fitted on the training data only.

An initial XGBoost baseline was successfully trained using the training dataset and evaluated on the held-out test dataset.

The baseline achieved a ROC-AUC of **0.7195**, with a defective-class recall of **0.1592**. These results establish the initial performance reference for the project.

A literature audit was also completed using a published JM1 software defect prediction study. Its reported ROC-AUC of 0.8716 is retained as a reference, with the experimental differences clearly documented.

**Week 1 deliverables establish the dataset, preprocessing pipeline, reproducible baseline, evaluation results, visual evidence, and literature reference required for the next phase of the project.**

Week 2 will focus on controlled model improvement experiments using training data only. The held-out test set will remain reserved for final evaluation after the experimental approach has been selected.