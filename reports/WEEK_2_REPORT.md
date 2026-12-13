# Week 2 Report — Hyperparameter Tuning and Ablation Studies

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
| **Milestone** | `Week 2` |

---

## 1. Introduction

During Week 1, the NASA PROMISE JM1 dataset was acquired, audited, preprocessed, and divided into training and testing subsets. An initial XGBoost baseline model was also trained and evaluated.

The objective of Week 2 was to improve and investigate the baseline model through systematic experimentation. The work focused on five-fold stratified cross-validation, hyperparameter tuning, class-weighting analysis, classification threshold analysis, and model-complexity ablation.

All Week 2 experiments were performed using the training dataset only. The independent holdout test dataset was not used for hyperparameter tuning, ablation studies, or threshold selection.

The primary evaluation metric remained ROC-AUC, while accuracy, precision, recall, F1-score, and Matthews Correlation Coefficient (MCC) were used as secondary evaluation metrics.

## 2. Week 2 Objectives

The main objectives were:

1. Establish a consistent baseline using five-fold stratified cross-validation.
2. Perform hyperparameter optimization using RandomizedSearchCV.
3. Investigate the effect of class weighting on minority-class detection.
4. Analyze classification thresholds using out-of-fold predictions.
5. Investigate the effect of XGBoost tree depth on predictive performance.
6. Compare experimental results and identify a candidate configuration for final evaluation.
7. Maintain separation between training-based experimentation and independent test evaluation.

## 3. Experimental Environment

| Component | Configuration |
|---|---|
| Programming Language | Python |
| Machine Learning Library | XGBoost |
| Data Processing | Pandas, NumPy |
| Model Evaluation | Scikit-learn |
| Dataset Format | Parquet |
| Dataset | NASA PROMISE JM1 |
| Training Samples | 7,129 |
| Number of Features | 21 |
| Target Variable | defects |
| Cross-Validation | 5-Fold Stratified |
| Random State | 42 |
| Primary Metric | ROC-AUC |
| Imputation | Median |
| Class Weighting | Investigated separately |

### 3.1 Training Dataset

The training dataset contained:

- Total training records: 7,129
- Non-defective modules: 5,524
- Defective modules: 1,605
- Input features: 21
- Target column: `defects`
- Missing feature values: 0

The training data was used for all Week 2 experiments.

### 3.2 Cross-Validation Strategy

Five-fold stratified cross-validation was used to evaluate model performance.

The following configuration was maintained:

- Number of folds: 5
- Shuffling: Enabled
- Random state: 42
- Stratification: Enabled

Each experiment used the same training data and cross-validation configuration.

Median imputation was fitted separately using each fold's training subset and then applied to its corresponding validation subset. This prevented validation-fold information from influencing imputation.

The holdout test dataset was excluded from all Week 2 experiments.

## 4. Baseline Model Cross-Validation

Before performing additional experiments, the baseline XGBoost model was evaluated using five-fold stratified cross-validation.

### 4.1 Baseline Model Parameters

| Parameter | Value |
|---|---:|
| Objective | binary:logistic |
| n_estimators | 200 |
| max_depth | 4 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| eval_metric | logloss |
| random_state | 42 |
| scale_pos_weight | 1.0 |
| Classification Threshold | 0.5 |

No class weighting was applied to the baseline model.

### 4.2 Fold-wise Results

| Fold | ROC-AUC | Accuracy | Precision | Recall | F1-score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.6603 | 0.7798 | 0.5368 | 0.1589 | 0.2452 | 0.1994 |
| 2 | 0.7045 | 0.7833 | 0.5789 | 0.1371 | 0.2217 | 0.2010 |
| 3 | 0.6945 | 0.7784 | 0.5301 | 0.1371 | 0.2178 | 0.1816 |
| 4 | 0.7003 | 0.7770 | 0.5146 | 0.1651 | 0.2500 | 0.1934 |
| 5 | 0.7073 | 0.7705 | 0.4634 | 0.1184 | 0.1886 | 0.1409 |

### 4.3 Baseline Cross-Validation Summary

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.0191 |
| Accuracy | 0.7778 | 0.0047 |
| Precision | 0.5248 | 0.0418 |
| Recall | 0.1433 | 0.0188 |
| F1-score | 0.2247 | 0.0246 |
| MCC | 0.1832 | 0.0249 |

### 4.4 Baseline Interpretation

The baseline model achieved a mean ROC-AUC of 0.6934 across five validation folds.

However, its mean recall was only 0.1433, indicating that the model identified a relatively small proportion of defective software modules at the default classification threshold of 0.5.

This demonstrated the need to investigate class imbalance, classification thresholds, and model configurations.

The baseline results were retained as the reference point for subsequent experiments.

## 5. Hyperparameter Tuning

### 5.1 Objective

Hyperparameter tuning was performed to investigate whether alternative XGBoost configurations could improve predictive performance.

RandomizedSearchCV was used with:

- Number of parameter combinations: 20
- Cross-validation folds: 5
- Scoring metric: ROC-AUC
- Random state: 42
- Data used: Training dataset only
- Preprocessing: Median imputation inside the cross-validation pipeline

### 5.2 Search Space

The following hyperparameters were investigated:

| Hyperparameter | Search Range |
|---|---|
| n_estimators | 100–500 |
| max_depth | 3–8 |
| learning_rate | 0.01–0.20 |
| subsample | 0.60–1.00 |
| colsample_bytree | 0.60–1.00 |
| min_child_weight | 1–8 |
| gamma | 0–0.50 |
| reg_lambda | 0.1–10 |

RandomizedSearchCV evaluated 20 sampled parameter configurations using five-fold cross-validation.

### 5.3 Best Hyperparameters

The best configuration identified by RandomizedSearchCV was:

| Hyperparameter | Best Value |
|---|---:|
| n_estimators | 408 |
| max_depth | 5 |
| learning_rate | 0.01534 |
| subsample | 0.93298 |
| colsample_bytree | 0.78370 |
| min_child_weight | 6 |
| gamma | 0.16685 |
| reg_lambda | 8.70602 |

### 5.4 Tuning Results

| Evaluation | ROC-AUC |
|---|---:|
| Baseline 5-fold CV | 0.6934 |
| Tuned model best CV score | 0.6968 |
| Improvement | +0.0034 |

The hyperparameter-tuned model achieved a best cross-validation ROC-AUC of approximately 0.6968.

This represents a modest improvement of approximately 0.0034 over the baseline cross-validation mean.

The three highest-scoring configurations produced very similar ROC-AUC values, indicating that the improvement was small rather than substantial.

### 5.5 Interpretation

Hyperparameter optimization provided a slight improvement in ROC-AUC.

However, the difference between the baseline and tuned model was relatively small. Therefore, the tuned configuration should be considered a promising candidate rather than a conclusively superior model.

The best configuration was saved as:

`models/xgboost_tuned_pipeline.joblib`

The tuning results were saved in:

- `results/tuning/tuning_summary.json`
- `results/tuning/randomized_search_results.csv`

## 6. Ablation Experiment 1 — Class Weighting

### 6.1 Objective

The JM1 dataset contains more non-defective modules than defective modules.

Class weighting was investigated to determine whether increasing the importance of defective modules during training could improve minority-class detection.

Two configurations were compared:

1. Baseline XGBoost without class weighting.
2. Class-weighted XGBoost using `scale_pos_weight`.

The class-weighting value was calculated separately within each fold using:

scale_pos_weight = Number of negative training samples / Number of positive training samples

The calculated values were approximately 3.44.

### 6.2 Experimental Configuration

| Setting | Configuration |
|---|---|
| Cross-validation | 5-Fold Stratified |
| Baseline scale_pos_weight | 1.0 |
| Weighted scale_pos_weight | Approximately 3.44 |
| Classification Threshold | 0.5 |
| Imputation | Median |
| Test Dataset Used | No |

### 6.3 Results

| Metric | Baseline | Class-Weighted |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.6918 |
| Accuracy | 0.7778 | 0.6936 |
| Precision | 0.5248 | 0.3757 |
| Recall | 0.1433 | 0.5452 |
| F1-score | 0.2247 | 0.4448 |
| MCC | 0.1832 | 0.2511 |

### 6.4 Performance Differences

| Metric | Weighted − Baseline |
|---|---:|
| ROC-AUC | -0.0016 |
| Accuracy | -0.0842 |
| Precision | -0.1491 |
| Recall | +0.4019 |
| F1-score | +0.2201 |
| MCC | +0.0679 |

### 6.5 Interpretation

Class weighting considerably improved the model's ability to identify defective software modules.

Recall increased from 0.1433 to 0.5452, while F1-score increased from 0.2247 to 0.4448.

MCC also improved from 0.1832 to 0.2511.

However, precision and accuracy decreased. This indicates that the weighted model identified more defective modules but also produced more false-positive predictions.

The ROC-AUC decreased slightly from 0.6934 to 0.6918.

Therefore, class weighting improved minority-class detection at the default threshold, but it did not improve the primary evaluation metric.

Both configurations were retained for further comparison.

The results were saved in:

- `results/ablation/class_weighting_results.csv`
- `results/ablation/class_weighting_summary.json`

## 7. Classification Threshold Analysis

### 7.1 Objective

The default classification threshold of 0.5 may not be optimal for an imbalanced dataset.

Threshold analysis was conducted to investigate how different probability thresholds affect classification performance.

Out-of-fold (OOF) probabilities were generated using five-fold stratified cross-validation for:

1. Baseline XGBoost.
2. Class-weighted XGBoost.

The holdout test dataset was not used.

### 7.2 Thresholds Investigated

Threshold values ranged from 0.10 to 0.90, using increments of 0.05.

The following metrics were calculated:

- Accuracy
- Precision
- Recall
- F1-score
- MCC

### 7.3 Results

| Metric | Baseline | Class-Weighted |
|---|---:|---:|
| Best F1 threshold | 0.20 | 0.45 |
| Best F1-score | 0.4476 | 0.4484 |
| Precision at best F1 | 0.3407 | 0.3461 |
| Recall at best F1 | 0.6523 | 0.6368 |
| Best MCC threshold | 0.30 | 0.55 |
| Best MCC | 0.2609 | 0.2626 |

### 7.4 Interpretation

The threshold analysis demonstrated that changing the classification threshold can substantially affect defective-module detection.

The baseline model achieved its highest observed F1-score at a threshold of 0.20.

The class-weighted model achieved its highest observed F1-score at a threshold of 0.45.

Both configurations produced similar best F1-scores.

The best MCC values were also close, with a slight advantage for the class-weighted model.

These results demonstrate that classification threshold selection is important when working with imbalanced software defect datasets.

**Methodological limitation:** The reported best F1 and MCC values are exploratory results calculated from the same out-of-fold predictions used to identify the best thresholds. They are not unbiased estimates of performance at a previously fixed threshold. A threshold must be frozen before independent holdout test evaluation. Further nested validation would be needed for an unbiased estimate of the complete threshold-selection procedure.

The generated files were:

- `results/threshold_analysis/oof_predictions.csv`
- `results/threshold_analysis/threshold_comparison.csv`
- `results/threshold_analysis/threshold_analysis_summary.json`

## 8. Ablation Experiment 2 — Model Complexity

### 8.1 Objective

The second ablation experiment investigated how XGBoost tree depth affects predictive performance.

Three configurations were compared:

| Experiment | max_depth |
|---|---:|
| Shallow Trees | 3 |
| Baseline Trees | 4 |
| Deeper Trees | 6 |

All other model parameters were kept unchanged.

Class weighting was disabled in this experiment.

### 8.2 Experimental Configuration

- Five-fold stratified cross-validation.
- Same training dataset.
- Same random state: 42.
- Median imputation fitted separately inside each fold.
- Classification threshold: 0.5.
- No class weighting.
- Holdout test dataset excluded.

### 8.3 Results

| Metric | Depth 3 | Depth 4 | Depth 6 |
|---|---:|---:|---:|
| ROC-AUC | 0.6943 | 0.6934 | 0.6894 |
| Accuracy | 0.7803 | 0.7778 | 0.7781 |
| Precision | 0.5491 | 0.5248 | 0.5236 |
| Recall | 0.1364 | 0.1433 | 0.1695 |
| F1-score | 0.2183 | 0.2247 | 0.2554 |
| MCC | 0.1886 | 0.1832 | 0.1998 |

### 8.4 Interpretation

The depth-3 model achieved the highest mean ROC-AUC of 0.6943, slightly above the baseline depth-4 model's 0.6934.

The depth-6 model achieved higher recall, F1-score, and MCC than the other configurations, but its ROC-AUC was lower.

This indicates that increasing tree depth affected the balance between identifying defective modules and overall ranking performance.

The ROC-AUC difference between depth 3 and depth 4 was only 0.0009. Consequently, the results do not establish a meaningful or statistically significant advantage for depth 3.

The results were saved in:

- `results/ablation/model_complexity_results.csv`
- `results/ablation/model_complexity_summary.json`

## 9. Overall Experimental Comparison

The following table summarizes the major Week 2 experiments.

| Experiment | Mean ROC-AUC | Mean F1-score | Mean MCC |
|---|---:|---:|---:|
| Baseline | 0.6934 | 0.2247 | 0.1832 |
| Class-Weighted | 0.6918 | 0.4448 | 0.2511 |
| Tree Depth 3 | 0.6943 | 0.2183 | 0.1886 |
| Tree Depth 4 | 0.6934 | 0.2247 | 0.1832 |
| Tree Depth 6 | 0.6894 | 0.2554 | 0.1998 |
| Hyperparameter-Tuned | 0.6968 | Not directly reported in the tuning summary | Not directly reported in the tuning summary |

**Note:** The tuned model's value is the best ROC-AUC selected by RandomizedSearchCV, while the other values are mean five-fold results. These values are useful for experimental comparison, but they are not all identical statistical summaries. The tuned model should be evaluated through a consistent validation procedure before final selection.

### 9.1 Main Findings

1. Hyperparameter tuning produced the highest observed cross-validation ROC-AUC of 0.6968.
2. Class weighting substantially improved recall, F1-score, and MCC at threshold 0.5.
3. Tree depth 3 achieved the highest ROC-AUC among the three complexity configurations.
4. Tree depth 6 provided better minority-class recall and F1-score than depths 3 and 4.
5. Threshold adjustment substantially improved the observed F1-score of both baseline and class-weighted models.
6. ROC-AUC improvements were relatively small, indicating that further evaluation is necessary.

## 10. Candidate Model Selection

Based on the primary evaluation metric, ROC-AUC, the hyperparameter-tuned XGBoost model is the leading candidate for the next evaluation stage.

Its best cross-validation ROC-AUC was approximately 0.6968, compared with 0.6934 for the baseline.

However, the improvement is modest, and the model should not be declared conclusively superior based only on the best score from a 20-configuration randomized search.

The class-weighted model remains an important alternative because it substantially improved defective-class recall and F1-score.

The final model and classification threshold will be selected using the established validation results and project evaluation priorities. The chosen configuration and threshold must be frozen before the independent test evaluation.

## 11. Data Leakage Prevention

Data leakage prevention was maintained throughout Week 2.

The following practices were followed:

1. All Week 2 experiments used `data/splits/train.parquet`.
2. The holdout test dataset was not used for hyperparameter tuning.
3. The holdout test dataset was not used for class-weighting selection.
4. The holdout test dataset was not used for threshold selection.
5. Median imputation was fitted separately within each cross-validation training fold.
6. Class weights were calculated using only the training labels of the corresponding fold.
7. The same stratified cross-validation configuration was used for the baseline and ablation experiments.

The threshold-selection metrics are explicitly treated as exploratory because the best threshold was selected using the same OOF predictions on which its reported performance was calculated.

## 12. Generated Files and Project Outputs

The following experiment outputs were generated during Week 2.

### Cross-Validation

- `results/cross_validation/baseline_cv_results.json`
- `results/cross_validation/baseline_cv_folds.csv`

### Hyperparameter Tuning

- `results/tuning/tuning_summary.json`
- `results/tuning/randomized_search_results.csv`
- `models/xgboost_tuned_pipeline.joblib`

### Class-Weighting Ablation

- `results/ablation/class_weighting_results.csv`
- `results/ablation/class_weighting_summary.json`

### Threshold Analysis

- `results/threshold_analysis/oof_predictions.csv`
- `results/threshold_analysis/threshold_comparison.csv`
- `results/threshold_analysis/threshold_analysis_summary.json`

### Model-Complexity Ablation

- `results/ablation/model_complexity_results.csv`
- `results/ablation/model_complexity_summary.json`

## 13. Conclusion

Week 2 focused on systematic experimentation and evaluation of the NASA PROMISE JM1 software defect prediction model.

The baseline XGBoost classifier achieved a mean five-fold ROC-AUC of 0.6934.

Randomized hyperparameter tuning achieved a best cross-validation ROC-AUC of approximately 0.6968, representing a modest improvement.

The class-weighting experiment demonstrated that minority-class detection could be improved substantially. Recall increased from 0.1433 to 0.5452, while F1-score increased from 0.2247 to 0.4448. However, ROC-AUC decreased slightly.

Threshold analysis demonstrated that adjusting classification thresholds could improve the balance between precision and recall. Model-complexity analysis showed that tree depth also influenced the prediction results.

Overall, the experiments provided useful evidence about the behavior of XGBoost on the imbalanced JM1 dataset.

The hyperparameter-tuned configuration is the leading candidate based on ROC-AUC, while the class-weighted configuration offers a stronger alternative when defective-module recall is prioritized.

The next stage will focus on final model selection, freezing the selected configuration and classification threshold, evaluating the independent holdout test dataset once, and completing the final project documentation.

---

**Week 2 Status:** Completed

**Primary Evaluation Metric:** ROC-AUC

**Best Observed Tuning CV ROC-AUC:** 0.6968

**Independent Holdout Test Dataset Used During Week 2:** No