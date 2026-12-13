# Week 3 Report — NASA PROMISE JM1 Software Defect Prediction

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
| **Milestone** | `Week 3 — redicting Defective Software Modules from Static Code Metrics: An XGBoost Study on the NASA PROMISE JM1 Dataset` |

---

## Abstract

Software defect prediction aims to identify software modules that are more likely to contain defects so that software testing and code review efforts can be prioritized. This study investigates the use of static code metrics and the Extreme Gradient Boosting (XGBoost) algorithm to predict defective and non-defective software modules using the NASA PROMISE JM1 dataset.

The dataset was obtained from OpenML (Dataset ID: 1053). Following dataset auditing and preprocessing, 8,912 records containing 21 predictor features were retained. A stratified 80:20 training-test split was created using a fixed random state of 42, resulting in 7,129 training records and 1,783 test records. Missing feature values were handled using median imputation fitted exclusively on the training data.

A baseline XGBoost classifier was evaluated, followed by five-fold stratified cross-validation, randomized hyperparameter optimization, class-weighting experiments, threshold analysis, and model-complexity ablation. The selected tuned XGBoost pipeline achieved a mean cross-validation ROC-AUC of 0.6968. On the final test evaluation, it achieved a ROC-AUC of 0.7190, accuracy of 0.7930, precision of 0.6701, recall of 0.1617, F1-score of 0.2605, and Matthews Correlation Coefficient (MCC) of 0.2552.

The results demonstrate that the model provides moderate discrimination between defective and non-defective modules but has a substantial limitation in identifying defective modules at the default classification threshold of 0.50. Error analysis revealed that 337 of 402 defective test records were incorrectly classified as non-defective. The study also examines the effects of class weighting and model complexity, compares results with published JM1 research, and reports training and inference efficiency.

Overall, this work provides a reproducible investigation of XGBoost-based software defect prediction and highlights the importance of evaluating recall and class imbalance alongside overall predictive performance.

## Keywords

Software Defect Prediction, NASA PROMISE JM1, XGBoost, Machine Learning, Static Code Metrics, Binary Classification, Class Imbalance, ROC-AUC, Software Quality.

---

## 1. Introduction

Software quality assurance is an important part of software development. Software defects can cause system failures, security vulnerabilities, unexpected behavior, and increased maintenance costs. As software systems become larger and more complex, manually inspecting and testing every software module becomes increasingly difficult and resource-intensive.

Software defect prediction uses historical software metrics and machine learning techniques to estimate whether a software module is likely to contain defects. These predictions can help development teams prioritize testing, code inspection, and quality assurance activities toward potentially problematic modules.

Static code metrics provide measurable characteristics of software without requiring the program to be executed. Examples include lines of code, cyclomatic complexity, design complexity, and Halstead metrics. Such measurements can represent different aspects of software size, complexity, and implementation characteristics.

Machine learning algorithms can learn patterns from these metrics and use them to classify software modules into defective and non-defective categories. However, software defect datasets frequently contain imbalanced class distributions, where non-defective modules significantly outnumber defective modules. Consequently, a model may achieve relatively high accuracy while failing to identify a large proportion of defective modules.

This project investigates the application of Extreme Gradient Boosting (XGBoost), an ensemble learning algorithm based on gradient-boosted decision trees, to software defect prediction using the NASA PROMISE JM1 dataset.

The investigation begins with a fixed baseline model and subsequently evaluates hyperparameter optimization, class weighting, classification thresholds, and model complexity. The final selected model is evaluated using a held-out test partition, with additional analysis of classification errors and computational efficiency.

The study emphasizes not only overall predictive performance but also the model's ability to identify defective modules, since missed defects can reduce the practical usefulness of a defect prediction system.

## 1.1 Problem Statement

Software development teams have limited time and resources for testing and code review. Inspecting every module with equal priority may be inefficient, particularly in large software projects.

The problem addressed in this study is to determine whether static code metrics from the NASA PROMISE JM1 dataset can be used by an XGBoost classifier to predict whether a software module is defective or non-defective.

The task is formulated as a supervised binary classification problem. The model receives 21 static code metric features and produces a predicted class and a probability of defectiveness.

The intended application is to support the prioritization of software testing and code review. The model is not intended to replace software testing, code inspection, or human quality assurance.

## 1.2 Aim and Objectives

The main aim of this project is to develop and evaluate an XGBoost-based machine learning model for predicting software defects using static code metrics from the NASA PROMISE JM1 dataset.

The specific objectives are:

1. Obtain and audit the NASA PROMISE JM1 dataset from OpenML.
2. Examine dataset dimensions, missing values, duplicate records, feature characteristics, and class distribution.
3. Prepare a reproducible stratified training-test split and verify that no records overlap between the partitions.
4. Develop an initial XGBoost baseline classifier.
5. Evaluate the baseline using ROC-AUC, accuracy, precision, recall, F1-score, and MCC.
6. Perform five-fold stratified cross-validation and randomized hyperparameter optimization using training data.
7. Investigate the effects of class weighting and model complexity through controlled experiments.
8. Analyze classification thresholds as an exploratory experiment.
9. Evaluate the selected model on the final test partition and examine its prediction errors.
10. Measure training time, model size, inference latency, and prediction throughput.
11. Compare the experimental findings with published research on the JM1 dataset.

## 1.3 Research Questions

This study addresses the following research questions:

- **RQ1:** How effectively can XGBoost predict defective and non-defective software modules using static code metrics?
- **RQ2:** Does hyperparameter optimization improve the model's cross-validation performance compared with the initial baseline?
- **RQ3:** How does class weighting affect recall, precision, F1-score, and ROC-AUC?
- **RQ4:** How does changing the maximum tree depth affect predictive performance?
- **RQ5:** What types of classification errors does the final model make?
- **RQ6:** What are the training and inference efficiency characteristics of the selected model?

## 2. Related Work and State-of-the-Art Benchmarking

### 2.1 Related Work

Software defect prediction has been studied using statistical learning, traditional machine learning, and ensemble-based classification techniques. Static code metrics, including lines of code, McCabe complexity, and Halstead measurements, are commonly used as predictors because they describe different characteristics of software modules.

Gangwar, Kumar, and Mishra (2021) investigated concept-drift detection and adaptation in software defect prediction. Their study introduced a paired-learner approach in which two learners monitor changes in data distributions and support model adaptation when concept drift is detected.

The authors evaluated their approach on publicly available software defect datasets, including NASA PROMISE JM1. Their experiments included Naive Bayes and Random Forest classifiers. For JM1, their paired-learner Random Forest approach achieved a ROC-AUC of 0.8716 using a window size of 100, compared with 0.8356 for the basic Random Forest classifier.

This research provides a relevant published reference for the present study because it evaluates predictive performance on the JM1 dataset using ROC-AUC. However, its experimental procedure differs from the fixed train-test split and conventional cross-validation approach used in this project.

### 2.2 State-of-the-Art Benchmark Comparison

The following table compares the published JM1 results with the results obtained in this project.

| Model / Approach | ROC-AUC | Source |
|---|---:|---|
| Basic Random Forest | 0.8356 | Gangwar et al. (2021) |
| Paired-Learner Random Forest (PL-RF) | **0.8716** | Gangwar et al. (2021) |
| Week 1 Baseline XGBoost | 0.7195 | This study |
| Week 3 Tuned XGBoost | 0.7190 | This study |

The published PL-RF approach achieved the highest reported ROC-AUC in this comparison. The tuned XGBoost model achieved a ROC-AUC of 0.7190, which is approximately 0.1526 below the published PL-RF result.

The baseline XGBoost achieved a ROC-AUC of 0.7195, indicating that hyperparameter optimization did not improve the final held-out ROC-AUC compared with the initial baseline.

These results show that the tuned XGBoost model did not outperform the selected published benchmark. The comparison is presented as a literature reference rather than a controlled head-to-head experiment.

### 2.3 Benchmark Comparability and Limitations

Although both studies use the NASA PROMISE JM1 dataset, their experimental protocols are different.

The published study reports 9,593 JM1 modules and evaluates its paired learners using a sequential, window-based procedure for concept-drift detection and adaptation. In contrast, this project obtained the OpenML JM1 dataset (ID 1053), which initially contained 10,885 records.

This project removed 1,973 exact duplicate records, resulting in 8,912 records. It then used a stratified 80:20 training-test split, with 7,129 training records and 1,783 test records.

The studies also differ in their model configurations, training procedures, and evaluation protocols. Consequently, differences in ROC-AUC cannot be attributed solely to the choice of classifier.

The published PL-RF score of 0.8716 is therefore used as a reference benchmark, not as proof that one approach would outperform the other under identical experimental conditions.

---

## 3. Dataset Description and Preprocessing

### 3.1 Dataset Source

This study uses the NASA PROMISE JM1 software defect prediction dataset obtained from OpenML.

Dataset details:

| Property | Description |
|---|---|
| Dataset name | NASA PROMISE JM1 |
| Source | OpenML |
| OpenML dataset ID | 1053 |
| Dataset version | 1 |
| Dataset format | Parquet |
| Learning task | Binary classification |
| Target variable | `defects` |
| Initial records | 10,885 |
| Initial columns | 22 |
| Predictor features | 21 |
| Target classes | Defective / Non-defective |

The dataset contains static software metrics describing software modules. The target variable `defects` indicates whether a module is classified as defective or non-defective.

### 3.2 Feature Description

The dataset contains 21 predictor features representing software size, complexity, and Halstead-related measurements.

| Feature | Description |
|---|---|
| `loc` | Lines of code |
| `v(g)` | Cyclomatic complexity |
| `ev(g)` | Essential complexity |
| `iv(g)` | Design complexity |
| `n` | Total number of operators and operands |
| `v` | Halstead volume |
| `l` | Halstead program length |
| `d` | Halstead difficulty |
| `i` | Halstead intelligence |
| `e` | Halstead effort |
| `b` | Halstead estimated bugs |
| `t` | Halstead time |
| `lOCode` | Lines of code |
| `lOComment` | Lines of comments |
| `lOBlank` | Blank lines |
| `locCodeAndComment` | Lines containing code and comments |
| `uniq_Op` | Unique operators |
| `uniq_Opnd` | Unique operands |
| `total_Op` | Total operators |
| `total_Opnd` | Total operands |
| `branchCount` | Number of branches |

All 21 predictor features were used as input variables, while `defects` was used as the target variable.

### 3.3 Dataset Audit

An initial dataset audit was performed to examine missing values, duplicate records, constant features, and class distribution.

The audit produced the following results:

| Audit Property | Result |
|---|---:|
| Original records | 10,885 |
| Original columns | 22 |
| Predictor features | 21 |
| Missing target values | 0 |
| Missing feature values | 25 |
| Duplicate records | 1,973 |
| Constant features | 0 |
| Non-defective records | 8,779 |
| Defective records | 2,106 |
| Non-defective percentage | 80.66% |
| Defective percentage | 19.34% |

The dataset exhibits class imbalance because non-defective records significantly outnumber defective records. This imbalance is important when interpreting accuracy, precision, and recall.

### 3.4 Data Cleaning and Preprocessing

The following preprocessing operations were performed:

1. **Duplicate removal:** Exact duplicate records were identified and removed. This reduced the dataset from 10,885 to 8,912 records.
2. **Target validation:** The target variable contained no missing values.
3. **Missing-value handling:** The 25 missing feature values were handled using median imputation.
4. **Feature validation:** The dataset contained 21 predictor features, with no constant features identified during the audit.
5. **Class encoding:** The target was represented as a binary classification variable, with 0 representing non-defective modules and 1 representing defective modules.
6. **Data splitting:** The cleaned dataset was divided into training and testing partitions using stratified sampling.

The median imputer was fitted using the training partition only and then applied to the test partition. This prevented information from the test partition from influencing the imputation process.

### 3.5 Training and Testing Split

A stratified 80:20 split was created using `random_state=42`.

| Partition | Total Records | Non-defective | Defective |
|---|---:|---:|---:|
| Training | 7,129 | 5,524 | 1,605 |
| Testing | 1,783 | 1,381 | 402 |
| **Total** | **8,912** | **6,905** | **2,007** |

The class proportions were maintained approximately across the two partitions.

An overlap verification was also performed, confirming zero shared records between the training and testing partitions.

The training partition was used for model fitting, cross-validation, and hyperparameter optimization. The testing partition was reserved for final evaluation.

**Protocol clarification:** The Week 1 baseline was also evaluated on this held-out test partition. Therefore, the Week 3 evaluation is a final evaluation of the frozen tuned model, but it is not the first-ever access to the test results. No Week 2 hyperparameter tuning or threshold selection was performed using the test partition.

### 3.6 Preprocessing Pipeline

The preprocessing and model workflow can be summarized as follows:

Original JM1 Dataset (10,885 records)

→ Dataset Audit

→ Remove Exact Duplicates (1,973 records)

→ Clean Dataset (8,912 records)

→ Stratified 80:20 Split

→ Training Data (7,129 records)

→ Test Data (1,783 records)

→ Fit Median Imputer on Training Data

→ Train and Optimize XGBoost Using Training Data

→ Evaluate Frozen Model on Test Data

This pipeline was designed to maintain reproducibility and prevent preprocessing leakage from the test partition.

## 4. Experimental Methodology

This study follows a structured experimental methodology to develop and evaluate an XGBoost-based software defect prediction model. The workflow includes dataset preparation, baseline model development, cross-validation, hyperparameter optimization, controlled ablation experiments, final model training, and holdout evaluation.

All experiments were conducted using Python and established machine learning libraries. A fixed random seed of 42 was used where applicable to support reproducibility.

### 4.1 Dataset Splitting Strategy

After removing duplicate records and preparing the dataset, the cleaned dataset contained 8,912 records and 21 predictor features.

The dataset was divided into training and testing partitions using a stratified 80:20 split with `random_state=42`.

| Partition | Number of Records | Percentage |
|---|---:|---:|
| Training | 7,129 | 80% |
| Testing | 1,783 | 20% |
| Total | 8,912 | 100% |

Stratification was applied to preserve the proportion of defective and non-defective records in both partitions.

The training partition contained 5,524 non-defective records and 1,605 defective records. The testing partition contained 1,381 non-defective records and 402 defective records.

An overlap verification check confirmed that no records were shared between the training and testing partitions.

### 4.2 Data Preprocessing

The preprocessing procedure was designed to prepare the dataset without allowing information from the test partition to influence model training.

The following operations were performed:

1. Duplicate records were removed from the original dataset.
2. The target variable `defects` was separated from the predictor features.
3. The dataset was divided into stratified training and testing partitions.
4. Missing feature values were handled using median imputation.
5. The median imputer was fitted on the training data and subsequently applied to the test data.

A total of 25 missing feature values were identified before imputation. No missing target labels were found.

The imputation procedure was incorporated into a Scikit-learn pipeline so that preprocessing and classification could be performed consistently.

No feature scaling was applied because the selected XGBoost tree-based classifier does not require standardization of numerical input features.

### 4.3 Baseline XGBoost Model

An initial XGBoost classifier was developed to establish a performance reference before conducting optimization experiments.

The baseline model used the following configuration:

| Parameter | Value |
|---|---:|
| Algorithm | XGBoost Classifier |
| Number of estimators | 200 |
| Maximum tree depth | 4 |
| Learning rate | 0.05 |
| Subsample | 0.8 |
| Column subsampling | 0.8 |
| Objective | Binary Logistic |
| Evaluation metric | Log Loss |
| Random state | 42 |
| Class weighting | None |
| Classification threshold | 0.50 |

The baseline classifier was trained using the training partition. Median imputation was fitted on training data only.

The baseline model achieved a holdout ROC-AUC of 0.7195, with an accuracy of 0.7908, precision of 0.6465, recall of 0.1592, F1-score of 0.2555, and MCC of 0.2443.

These results provided the initial reference for subsequent experiments.

### 4.4 Cross-Validation Strategy

Five-fold stratified cross-validation was used to assess model performance on the training partition.

The training data was divided into five folds. In each iteration, four folds were used for training and the remaining fold was used for validation. Each fold served as the validation set exactly once.

The following configuration was used:

- Cross-validation method: StratifiedKFold
- Number of folds: 5
- Shuffle: Enabled
- Random state: 42
- Primary scoring metric: ROC-AUC

Median imputation was performed within each training fold using a pipeline. This ensured that the imputation statistics for each validation fold were calculated without using that fold's feature values during fitting.

The mean and standard deviation across the five validation folds were used to summarize cross-validation performance.

### 4.5 Hyperparameter Optimization

RandomizedSearchCV was used to investigate alternative XGBoost configurations.

The search was conducted using the training partition and five-fold stratified cross-validation. A total of 20 parameter combinations were evaluated.

The optimization objective was to maximize mean cross-validation ROC-AUC.

The search explored the following parameters:

| Hyperparameter | Search Range |
|---|---|
| `n_estimators` | Integer values from 100 to 500 |
| `max_depth` | Integer values from 3 to 8 |
| `learning_rate` | Log-uniform distribution from 0.01 to 0.20 |
| `subsample` | Uniform distribution from 0.60 to 1.00 |
| `colsample_bytree` | Uniform distribution from 0.60 to 1.00 |
| `min_child_weight` | Integer values from 1 to 8 |
| `gamma` | Uniform distribution from 0.00 to 0.50 |
| `reg_lambda` | Log-uniform distribution from 0.10 to 10.00 |

The best configuration achieved a mean cross-validation ROC-AUC of approximately 0.6968.

The selected hyperparameters were:

| Hyperparameter | Selected Value |
|---|---:|
| `n_estimators` | 408 |
| `max_depth` | 5 |
| `learning_rate` | 0.01534 |
| `subsample` | 0.93298 |
| `colsample_bytree` | 0.78370 |
| `min_child_weight` | 6 |
| `gamma` | 0.16685 |
| `reg_lambda` | 8.70602 |

The selected model was stored as a Scikit-learn pipeline containing median imputation and the tuned XGBoost classifier.

Because the best configuration was selected from 20 candidates, its best cross-validation score may contain some selection optimism. It should therefore not be interpreted as an unbiased estimate of generalization performance.

### 4.6 Controlled Ablation Experiments

Ablation experiments were conducted to investigate the effects of class weighting and model complexity.

**A. Class-weighting experiment**

The baseline configuration was compared with a class-weighted XGBoost classifier. The positive-class weight was calculated using the ratio of non-defective to defective training records within each training fold.

The purpose was to investigate whether increasing the importance of defective modules could improve defect detection.

**B. Model-complexity experiment**

The maximum tree depth was varied while keeping the other baseline hyperparameters unchanged.

The following configurations were evaluated:

- Maximum depth = 3
- Maximum depth = 4
- Maximum depth = 6

Each configuration was assessed using the same five-fold stratified cross-validation strategy.

These experiments helped examine the relationship between model complexity and predictive performance.

### 4.7 Classification Threshold Analysis

The default classification threshold of 0.50 was used for the baseline and final holdout evaluations.

An additional exploratory threshold analysis was conducted using pooled out-of-fold predictions from the training partition.

Threshold values from 0.10 to 0.90, in increments of 0.05, were examined for both baseline and class-weighted models.

The analysis investigated how changing the decision threshold affected precision, recall, F1-score, and MCC.

The threshold experiments were exploratory and were not used to modify the final model's classification threshold. The final model retained the predefined threshold of 0.50.

### 4.8 Final Model Training

After hyperparameter optimization and experimental comparison, the tuned XGBoost pipeline was selected for final evaluation.

The selected pipeline was fitted using the complete training partition containing 7,129 records and 21 predictor features.

The median imputer was fitted on the complete training partition before the tuned classifier was trained.

The final model was saved as:

`models/final_xgboost_pipeline.joblib`

The final training process did not use the test partition for fitting or parameter optimization.

### 4.9 Final Holdout Evaluation Protocol and Methodological Limitation

The selected final model was evaluated on the 1,783-record test partition using the predefined classification threshold of 0.50.

The evaluation included ROC-AUC, accuracy, precision, recall, F1-score, MCC, average precision, and a confusion matrix.

An important methodological limitation must be acknowledged: the holdout partition had already been evaluated during the Week 1 baseline experiment. Therefore, the Week 3 evaluation is a final assessment of the selected model on the same previously inspected holdout partition, rather than a first-ever evaluation on an untouched test set.

The Week 3 results were not used to conduct further hyperparameter optimization, select features, or adjust the final classification threshold. Consequently, the holdout results should be interpreted with this limitation in mind.

# 5. Results and Discussion

This section presents the experimental findings obtained from the baseline model, cross-validation, hyperparameter optimization, controlled ablation experiments, final holdout evaluation, error analysis, and computational efficiency analysis.

The results are discussed in relation to the research questions and the practical requirements of software defect prediction.

## 5.1 Baseline Model Performance

The initial XGBoost classifier was evaluated using the held-out test partition containing 1,783 software modules.

The baseline model used the predefined classification threshold of 0.50.

**Table 5.1. Baseline XGBoost performance**

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.7195 |
| Accuracy | 0.7908 |
| Precision | 0.6465 |
| Recall | 0.1592 |
| F1-score | 0.2555 |
| MCC | 0.2443 |

The baseline classifier achieved a ROC-AUC of 0.7195, indicating moderate discrimination between defective and non-defective modules.

However, its recall was only 0.1592. This indicates that the model identified a relatively small proportion of the actual defective modules at the default classification threshold.

Although the accuracy was approximately 79.08%, accuracy alone does not adequately describe the model's performance because the dataset contains substantially more non-defective than defective records.

These findings motivated the investigation of class weighting, threshold selection, and alternative model configurations.

## 5.2 Cross-Validation Performance

Five-fold stratified cross-validation was conducted on the training partition to assess the consistency of the baseline model.

**Table 5.2. Baseline five-fold cross-validation results**

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.0191 |
| Accuracy | 0.7778 | 0.0047 |
| Precision | 0.5248 | 0.0418 |
| Recall | 0.1433 | 0.0188 |
| F1-score | 0.2247 | 0.0246 |
| MCC | 0.1832 | 0.0249 |

The baseline cross-validation ROC-AUC was 0.6934 with a standard deviation of 0.0191.

The relatively small variation in ROC-AUC across the folds suggests that the baseline model produced reasonably consistent discrimination performance under the selected cross-validation procedure.

However, recall remained low across the folds, confirming that identifying defective modules was a major challenge.

The difference between cross-validation ROC-AUC and holdout ROC-AUC should be interpreted cautiously because the two evaluations use different data partitions and evaluation procedures.

## 5.3 Hyperparameter Optimization Results

RandomizedSearchCV evaluated 20 XGBoost configurations using five-fold stratified cross-validation.

The best configuration achieved a mean ROC-AUC of 0.6968.

**Table 5.3. Hyperparameter optimization summary**

| Description | Result |
|---|---:|
| Search strategy | RandomizedSearchCV |
| Number of parameter combinations | 20 |
| Cross-validation folds | 5 |
| Best mean ROC-AUC | 0.6968 |
| Search execution time | 98.0776 seconds |

The best configuration used 408 estimators, a maximum tree depth of 5, a learning rate of approximately 0.01534, and a regularization parameter of approximately 8.70602.

The tuned cross-validation ROC-AUC was slightly higher than the baseline cross-validation ROC-AUC of 0.6934.

The improvement was approximately 0.0034 ROC-AUC points. This is a relatively small improvement and should not be interpreted as evidence of a substantial performance gain.

Furthermore, the three highest-ranked search configurations achieved very similar ROC-AUC scores. This indicates that the search did not identify a clearly superior configuration among the evaluated candidates.

## 5.4 Class-Weighting Ablation Results

The class-weighting experiment investigated whether increasing the importance of defective software modules could improve defect detection.

The baseline and class-weighted configurations were evaluated using five-fold stratified cross-validation.

**Table 5.4. Baseline versus class-weighted XGBoost**

| Metric | Baseline | Class Weighted |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.6918 |
| Accuracy | 0.7778 | 0.6936 |
| Precision | 0.5248 | 0.3757 |
| Recall | 0.1433 | 0.5452 |
| F1-score | 0.2247 | 0.4448 |
| MCC | 0.1832 | 0.2511 |

The class-weighted model substantially increased recall from 0.1433 to 0.5452.

Its F1-score also improved from 0.2247 to 0.4448, while MCC increased from 0.1832 to 0.2511.

However, this improvement came with a reduction in accuracy from 0.7778 to 0.6936 and precision from 0.5248 to 0.3757. ROC-AUC also decreased slightly from 0.6934 to 0.6918.

These findings demonstrate the trade-off between identifying more defective modules and generating additional false-positive predictions.

For a defect prediction application, higher recall may be useful because missed defects can be costly. However, the additional review workload caused by false positives must also be considered.

The class-weighting experiment therefore demonstrates that the classification behavior can be changed substantially, even when ROC-AUC remains nearly unchanged.

## 5.5 Model-Complexity Ablation Results

The model-complexity experiment examined three maximum tree-depth configurations while keeping the other baseline parameters unchanged.

**Table 5.5. Maximum tree-depth comparison**

| Maximum Depth | ROC-AUC | Accuracy | Precision | Recall | F1-score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.6943 | 0.7803 | 0.5491 | 0.1364 | 0.2183 | 0.1886 |
| 4 | 0.6934 | 0.7778 | 0.5248 | 0.1433 | 0.2247 | 0.1832 |
| 6 | 0.6894 | 0.7781 | 0.5236 | 0.1695 | 0.2554 | 0.1998 |

The depth-3 configuration achieved the highest ROC-AUC of 0.6943 and the highest accuracy and precision among the three configurations.

The depth-6 configuration achieved the highest recall, F1-score, and MCC.

Increasing tree depth therefore changed the classification behavior, improving the detection of defective modules in this experiment while slightly reducing ROC-AUC.

The results suggest that model complexity involves a trade-off between discrimination performance and the classification metrics associated with the positive class.

No single depth configuration was superior across all evaluation metrics.

## 5.6 Classification Threshold Analysis

An exploratory threshold analysis was conducted using pooled out-of-fold predictions from the training partition.

The objective was to understand how classification thresholds affect the balance between precision and recall.

**Table 5.6. Best exploratory thresholds**

| Model | Selection Criterion | Threshold | Precision | Recall | F1-score | MCC |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Best F1 | 0.20 | 0.3407 | 0.6523 | 0.4476 | — |
| Baseline | Best MCC | 0.30 | — | — | — | 0.2609 |
| Class Weighted | Best F1 | 0.45 | 0.3461 | 0.6368 | 0.4484 | — |
| Class Weighted | Best MCC | 0.55 | — | — | — | 0.2626 |

The exploratory results demonstrate that lowering the classification threshold can substantially increase recall.

For the baseline model, the threshold maximizing F1-score was 0.20, producing a recall of 0.6523.

However, the threshold analysis used the same pooled out-of-fold predictions to identify and assess the best threshold. Consequently, the reported best-threshold performance may be optimistic.

These exploratory thresholds were not adopted for the final model. The final holdout evaluation retained the predefined threshold of 0.50.

## 5.7 Final Tuned Model Performance

The selected tuned XGBoost pipeline was trained using all 7,129 training records and evaluated on the 1,783-record holdout partition.

The final model achieved the following results at the classification threshold of 0.50.

**Table 5.7. Final tuned XGBoost holdout performance**

| Evaluation Metric | Final Result |
|---|---:|
| ROC-AUC | 0.7190 |
| Accuracy | 0.7930 |
| Precision | 0.6701 |
| Recall | 0.1617 |
| F1-score | 0.2605 |
| MCC | 0.2552 |
| Average Precision | 0.4416 |

The final tuned model achieved a ROC-AUC of 0.7190 and an accuracy of 0.7930.

Its precision was 0.6701, indicating that approximately 67.01% of the modules predicted as defective were actually defective.

However, recall was only 0.1617, showing that the model detected approximately 16.17% of the defective modules in the test partition.

The F1-score of 0.2605 reflects the imbalance between precision and recall. The MCC of 0.2552 indicates a limited but positive level of overall classification association.

Average Precision was 0.4416, providing an additional summary of precision-recall performance.

Overall, the final model achieved moderate discrimination performance but remained limited in detecting defective modules at the default threshold.

## 5.8 Final Confusion Matrix Analysis

The final model produced the following confusion matrix.

**Table 5.8. Final confusion matrix**

| Actual Class | Predicted Non-Defective | Predicted Defective |
|---|---:|---:|
| Non-Defective | 1,349 | 32 |
| Defective | 337 | 65 |

The matrix contains:

- True Negatives (TN): 1,349
- False Positives (FP): 32
- False Negatives (FN): 337
- True Positives (TP): 65

The model correctly classified 1,349 non-defective modules and 65 defective modules.

It incorrectly classified 337 defective modules as non-defective, while only 32 non-defective modules were incorrectly classified as defective.

The large number of false negatives is an important limitation. In a practical software quality assurance setting, these missed defective modules could remain unprioritized for additional inspection.

The relatively small number of false positives suggests that the model was conservative in predicting the defective class at the selected threshold.

## 5.9 Error Analysis

A separate error analysis examined the characteristics of the final model's true-positive, true-negative, false-positive, and false-negative predictions.

The model produced 369 incorrect predictions out of 1,783 test records.

**Table 5.9. Classification error summary**

| Error Category | Count |
|---|---:|
| False Positives | 32 |
| False Negatives | 337 |
| Total Incorrect Predictions | 369 |

The false-negative rate was 0.8383, meaning that approximately 83.83% of the actual defective modules were missed by the model.

The false-positive rate was 0.0232, indicating that approximately 2.32% of actual non-defective modules were incorrectly classified as defective.

The feature comparison analysis identified differences between several groups.

For false negatives compared with true positives, the mean values of some metrics were substantially lower among false negatives:

- `ev(g)`: standardized difference approximately -1.18.
- `loc`: standardized difference approximately -1.16.
- `branchCount`: standardized difference approximately -1.11.

For false positives compared with true negatives, several complexity-related metrics were higher among false positives:

- `loc`: standardized difference approximately 1.69.
- `v(g)`: standardized difference approximately 1.26.
- `branchCount`: standardized difference approximately 1.25.

These findings are exploratory associations between feature values and prediction groups. They do not establish that any individual metric caused a prediction error.

The analysis suggests that the model may have difficulty distinguishing certain defective and non-defective modules based on the available static code metrics.

Further investigation using additional software metrics, alternative classification strategies, and more representative datasets may help address these errors.

## 5.10 Engineering and Computational Efficiency

The final model was also evaluated in terms of training time, saved model size, inference latency, and prediction throughput.

**Table 5.10. Engineering efficiency results**

| Engineering Metric | Result |
|---|---:|
| Training records | 7,129 |
| Training time | 2.0273 seconds |
| Saved model size | 0.7658 MB |
| Test records per batch | 1,783 |
| Average batch inference time | 0.019022 seconds |
| Average latency per record | 0.010669 milliseconds |
| Prediction throughput | 93,733.72 records/second |
| Best batch inference time | 0.017581 seconds |
| Worst batch inference time | 0.025904 seconds |

The final model required approximately 2.03 seconds to train on the available training partition.

Its saved pipeline size was approximately 0.77 MB, indicating a compact model artifact.

During the benchmark, the model processed a batch of 1,783 test records in an average of approximately 0.019 seconds.

The measured throughput was approximately 93,734 records per second.

These measurements indicate that the selected pipeline is computationally efficient for batch prediction on the tested desktop environment.

However, the benchmark was conducted on a Windows 10 desktop environment using the recorded Python and machine learning library versions. It does not establish equivalent performance on mobile devices, embedded systems, or other hardware configurations.

The benchmark also measures prediction execution after the model and test data have been loaded. Model loading and data loading time are excluded.

## 5.11 Comparison with Published JM1 Research

The experimental results were compared with published research by Gangwar, Kumar, and Mishra (2021), titled *A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction*.

The paper reports the following JM1 ROC-AUC results:

**Table 5.11. Published research and project comparison**

| Model / Study | JM1 ROC-AUC |
|---|---:|
| Random Forest reported in published study | 0.8356 |
| PL-RF reported in published study | 0.8716 |
| This project: Week 1 baseline XGBoost | 0.7195 |
| This project: Week 3 tuned XGBoost | 0.7190 |

The published study reports a higher ROC-AUC than the XGBoost models developed in this project.

However, these values should not be treated as a direct controlled comparison or a definitive ranking of the algorithms.

The published work uses a paired-learner approach with concept-drift detection and adaptation, while this project uses a conventional XGBoost classification pipeline.

The dataset preparation and evaluation protocols also differ. The published study reports 9,593 JM1 modules, whereas the OpenML dataset used in this project contained 10,885 raw records before duplicate removal and 8,912 records after preprocessing.

Differences in dataset versions, preprocessing, feature handling, validation procedures, and experimental design can influence the reported results.

Therefore, the comparison provides research context rather than proof that one algorithm is universally superior.

## 5.12 Overall Discussion

The experimental findings provide several important observations.

First, the tuned XGBoost model achieved a slightly higher cross-validation ROC-AUC than the baseline configuration, but the improvement was small. The final holdout ROC-AUC was 0.7190, which was very close to the baseline holdout ROC-AUC of 0.7195.

Second, class weighting substantially improved cross-validation recall and F1-score. However, it reduced accuracy and precision, demonstrating the trade-off involved in identifying a larger proportion of defective modules.

Third, the model-complexity experiment showed that increasing maximum tree depth changed the balance between ROC-AUC, recall, F1-score, and MCC. The depth-6 configuration achieved better recall and F1-score than the shallower configurations, but its ROC-AUC was lower.

Fourth, threshold analysis demonstrated that a lower threshold could improve recall. However, the selected threshold results were exploratory and were not adopted for final evaluation.

Fifth, the final error analysis showed that the model missed a large proportion of defective modules. This is the most important practical limitation of the selected model.

Finally, the engineering analysis demonstrated that the model was compact and fast for batch inference on the tested desktop environment.

Taken together, the findings indicate that XGBoost can learn useful patterns from static code metrics in the JM1 dataset, but the resulting model does not yet provide sufficiently strong defective-module detection at the default threshold to be used as an independent software quality assurance mechanism.

The model is better considered a supplementary prioritization tool whose predictions should be combined with testing, code review, and engineering judgment.

# 6. Limitations and Threats to Validity

Although the experiments demonstrate the applicability of XGBoost to software defect prediction, several limitations should be considered when interpreting the findings.

## 6.1 Dataset Limitations

This study uses the NASA PROMISE JM1 dataset, which contains static code metrics and binary defect labels.

The dataset represents a particular software project and may not capture the characteristics of all modern software systems, programming languages, development practices, or software architectures.

Consequently, the findings may not generalize directly to other software projects or contemporary development environments.

The dataset also contains class imbalance, with non-defective modules representing approximately 80.66% of the cleaned records. This imbalance affects the interpretation of accuracy and creates challenges in detecting defective modules.

## 6.2 Duplicate Removal and Preprocessing

The original OpenML dataset contained 10,885 records, including 1,973 duplicate rows.

These duplicate rows were removed before model development, producing a cleaned dataset of 8,912 records.

Although duplicate removal reduces repeated observations, the impact of duplicate records on the original dataset's experimental structure and comparability with published studies must be considered.

The preprocessing and evaluation results are therefore specific to the cleaned dataset used in this project.

## 6.3 Class Imbalance and False Negatives

The final tuned model achieved a recall of 0.1617 on the holdout partition.

This means that the model identified only a relatively small proportion of the actual defective modules at the default classification threshold of 0.50.

The large number of false negatives represents a significant limitation for practical defect detection.

Although class weighting improved recall during cross-validation, it also reduced precision and accuracy. Selecting an appropriate balance depends on the cost of missed defects and the additional effort required to investigate false-positive predictions.

## 6.4 Model and Feature Limitations

The project uses a single primary learning algorithm, XGBoost, with a limited set of static code metrics.

The experiments do not establish whether the model would outperform a comprehensive collection of alternative machine learning algorithms under an identical evaluation protocol.

Furthermore, static code metrics cannot represent every factor associated with software defects. Factors such as development history, code changes, developer practices, dependencies, and testing information are not included in the current feature set.

## 6.5 Evaluation Protocol Limitation

The holdout test partition was evaluated during the Week 1 baseline experiment and reused for the Week 3 final evaluation.

Although the final holdout results were not used for additional hyperparameter optimization, feature selection, or threshold selection, the partition was not an entirely unseen evaluation set at the end of the complete project.

This limitation may affect the interpretation of the final results and should be considered when assessing their generalization reliability.

The randomized hyperparameter search also selected the best result from 20 candidates using cross-validation. The resulting best cross-validation score may therefore contain selection optimism.

In addition, the exploratory threshold analysis identified and assessed thresholds using the same pooled out-of-fold predictions. Its best-threshold results should not be interpreted as unbiased estimates of performance on new data.

## 6.6 External Validity

The comparison with published JM1 research is not a direct benchmark because the published study and this project use different experimental approaches and potentially different dataset preparation and evaluation procedures.

The reported SOTA values provide context but do not establish a controlled comparison.

Similarly, the computational efficiency measurements were obtained on the available Windows desktop environment. They should not be generalized to other hardware without additional benchmarking.

# 7. Future Work

Several improvements could be investigated in future research.

1. **Improved defect detection:** Investigate alternative class-imbalance strategies, cost-sensitive learning, and threshold selection using a separate validation procedure.
2. **Additional machine learning algorithms:** Compare XGBoost with Random Forest, LightGBM, CatBoost, Support Vector Machines, and other suitable classifiers under a consistent experimental protocol.
3. **Additional software metrics:** Incorporate process metrics, code-change information, historical defect data, and other relevant software engineering features where available.
4. **Feature analysis:** Investigate feature importance and explainability techniques such as SHAP to understand the factors associated with model predictions.
5. **Independent external validation:** Evaluate the selected model on additional software defect datasets and, where possible, use a genuinely untouched test partition.
6. **Temporal evaluation:** Investigate time-aware validation and concept-drift adaptation to determine whether the model remains useful as software projects evolve.
7. **Operational evaluation:** Measure prediction latency, memory consumption, and throughput on additional hardware environments.
8. **Cost-sensitive evaluation:** Incorporate the practical costs of missed defects and unnecessary code inspections into model selection.

These directions could improve the reliability, interpretability, and practical usefulness of machine learning-based software defect prediction.

# 8. Conclusion

This project investigated the use of Extreme Gradient Boosting (XGBoost) for software defect prediction using the NASA PROMISE JM1 dataset.

The dataset was audited and preprocessed to produce 8,912 records containing 21 predictor features. A stratified 80:20 split was used to create 7,129 training records and 1,783 test records.

The experimental workflow included the development of a baseline classifier, five-fold stratified cross-validation, randomized hyperparameter optimization, class-weighting experiments, model-complexity ablation, exploratory threshold analysis, final model training, and holdout evaluation.

The selected tuned XGBoost pipeline achieved a final holdout ROC-AUC of 0.7190 and an accuracy of 0.7930. However, its recall was 0.1617, indicating that the model missed a substantial proportion of defective software modules at the default classification threshold.

The class-weighting experiment demonstrated that recall could be improved during cross-validation, increasing from 0.1433 to 0.5452, although this improvement was accompanied by reduced precision and accuracy.

The error analysis further highlighted the challenge of identifying defective modules, with 337 false-negative predictions among 402 actual defective test records.

The engineering analysis showed that the selected model had a compact saved size of approximately 0.7658 MB and an average batch inference time of approximately 0.019 seconds for 1,783 records on the tested desktop environment.

Overall, the study demonstrates that XGBoost can identify patterns associated with software defects using static code metrics. However, the results also show that moderate ROC-AUC and accuracy do not necessarily imply strong defect detection capability.

The selected model should therefore be considered a supplementary software testing prioritization tool rather than a replacement for software testing, code review, or quality assurance processes.

Future work involving improved class-imbalance handling, additional software metrics, alternative algorithms, temporal validation, and independent external testing could help improve the reliability and practical value of software defect prediction systems.

# 9. References

1. Gangwar, A., Kumar, S., & Mishra, A. (2021). A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction. *Applied Sciences, 11*(14), 6663. https://doi.org/10.3390/app11146663

2. OpenML. (n.d.). *JM1 Dataset (Dataset ID: 1053, Version 1).* OpenML. https://www.openml.org/d/1053

3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

4. Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

5. NASA PROMISE Repository. *JM1 Software Defect Dataset.* Public software engineering research dataset.

# 10. AI Assistance Disclosure

Generative AI assistance was used during the development and documentation of this project to support planning, code explanation, debugging, report organization, and technical writing.

The project implementation, execution of experiments, generation of evaluation outputs, and verification of reported metrics were performed as part of the student's project workflow.

AI-generated suggestions and draft documentation were reviewed and checked against the project's source code, saved experiment outputs, and available references before inclusion in the report.

The author remains responsible for the correctness, reproducibility, interpretation, and academic integrity of the submitted work.

