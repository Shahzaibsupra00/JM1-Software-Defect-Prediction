# Week 3 — Consolidated Ablation Study Results

**Project:** NASA PROMISE JM1 Software Defect Prediction  
**Model:** XGBoost Classifier  
**Dataset:** OpenML NASA PROMISE JM1 (ID: 1053)  
**Primary Evaluation Metric:** ROC-AUC  
**Cross-Validation:** 5-Fold Stratified Cross-Validation  
**Random State:** 42

## 1. Introduction

This document consolidates the experimental results obtained during Week 2. The experiments investigated the effects of hyperparameter tuning, class weighting, classification threshold selection, and model complexity on software defect prediction performance.

All model development experiments used the training partition only. The holdout test partition was excluded from these experiments.

## 2. Baseline Cross-Validation

The baseline XGBoost model was evaluated using five-fold stratified cross-validation.

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.0191 |
| Accuracy | 0.7778 | 0.0047 |
| Precision | 0.5248 | 0.0418 |
| Recall | 0.1433 | 0.0188 |
| F1-score | 0.2247 | 0.0246 |
| MCC | 0.1832 | 0.0249 |

The baseline achieved a mean ROC-AUC of 0.6934. Its relatively low recall indicates difficulty identifying defective software modules.

## 3. Hyperparameter Tuning

RandomizedSearchCV was performed using 20 parameter combinations and five-fold stratified cross-validation.

**Best recorded cross-validation ROC-AUC:** 0.6968185

### Selected parameters

| Parameter | Selected value |
|---|---:|
| n_estimators | 408 |
| max_depth | 5 |
| learning_rate | 0.0153417 |
| subsample | 0.9329771 |
| colsample_bytree | 0.7836996 |
| min_child_weight | 6 |
| gamma | 0.1668543 |
| reg_lambda | 8.7060209 |

The selected candidate achieved a small improvement over the baseline cross-validation ROC-AUC. Because this is the maximum score selected from 20 candidates, it may contain model-selection optimism.

## 4. Class Weighting Ablation

The effect of class weighting was evaluated using the `scale_pos_weight` parameter.

| Metric | Baseline | Class-Weighted |
|---|---:|---:|
| ROC-AUC | 0.6934 | 0.6918 |
| Accuracy | 0.7778 | 0.6936 |
| Precision | 0.5248 | 0.3757 |
| Recall | 0.1433 | 0.5452 |
| F1-score | 0.2247 | 0.4448 |
| MCC | 0.1832 | 0.2511 |

Class weighting substantially improved defective-class recall and F1-score. However, precision and accuracy decreased, while ROC-AUC declined slightly.

This indicates a trade-off between identifying more defective modules and increasing false-positive predictions.

## 5. Classification Threshold Analysis

Out-of-fold predictions were generated using five-fold stratified cross-validation. Different classification thresholds were investigated.

### Best F1-score thresholds

| Model | Threshold | F1-score | Precision | Recall |
|---|---:|---:|---:|---:|
| Baseline | 0.20 | 0.4476 | 0.3407 | 0.6523 |
| Class-Weighted | 0.45 | 0.4484 | 0.3461 | 0.6368 |

### Best MCC thresholds

| Model | Threshold | MCC |
|---|---:|---:|
| Baseline | 0.30 | 0.2609 |
| Class-Weighted | 0.55 | 0.2626 |

The two approaches achieved very similar best F1-scores.

**Methodological limitation:** These thresholds were selected and assessed using the same pooled out-of-fold predictions. Their reported performance is exploratory and potentially optimistic. They were not used to change the frozen final model's decision threshold, which remained 0.50.

## 6. Model Complexity Ablation

The maximum tree depth was varied while the remaining baseline parameters were kept unchanged.

| Maximum Depth | ROC-AUC | Accuracy | Precision | Recall | F1-score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 0.6943 | 0.7803 | 0.5491 | 0.1364 | 0.2183 | 0.1886 |
| 4 | 0.6934 | 0.7778 | 0.5248 | 0.1433 | 0.2247 | 0.1832 |
| 6 | 0.6894 | 0.7781 | 0.5236 | 0.1695 | 0.2554 | 0.1998 |

Depth 3 achieved the highest mean ROC-AUC, while depth 6 achieved the highest recall, F1-score, and MCC at the default threshold of 0.50.

The differences in ROC-AUC were small, indicating that changing maximum tree depth did not substantially improve ranking performance.

## 7. Consolidated Experimental Findings

| Experiment | Main observation |
|---|---|
| Baseline CV | Mean ROC-AUC of 0.6934 |
| Hyperparameter tuning | Best selected CV ROC-AUC of 0.6968 |
| Class weighting | Increased recall to 0.5452 |
| Threshold analysis | Best exploratory F1-score of 0.4484 |
| Model complexity | Depth 3 achieved ROC-AUC of 0.6943 |

## 8. Overall Discussion

The experiments demonstrate that different model configurations affect software defect prediction performance in different ways.

Hyperparameter tuning produced only a modest improvement in cross-validation ROC-AUC. Class weighting improved minority-class detection but reduced precision and accuracy. Threshold analysis showed that lower or adjusted thresholds can increase recall and F1-score, although the results require cautious interpretation because threshold selection and assessment used the same out-of-fold predictions.

The model complexity experiment indicated that a shallower model achieved the highest ROC-AUC among the tested depths, while a deeper model improved recall and F1-score.

No single experiment improved all evaluation metrics simultaneously. This highlights the importance of considering both ranking performance and minority-class detection when evaluating software defect prediction models.

## 9. Reproducibility and Data Leakage Prevention

All Week 2 experiments used the training partition and five-fold stratified cross-validation.

The median imputer was fitted separately within each training fold. Class weights were calculated from the corresponding fold's training labels.

The holdout test dataset was not used for hyperparameter tuning, ablation selection, or threshold selection during Week 2.

The final model and threshold were frozen before the Week 3 final evaluation.

## 10. Conclusion

The ablation experiments provided useful evidence about the effects of class weighting, decision thresholds, hyperparameter tuning, and model complexity.

Although the tuned model achieved the highest selected cross-validation ROC-AUC among the evaluated candidates, its improvement over the baseline was small. Class weighting and threshold adjustment offered improvements in defect recall, but introduced trade-offs in precision and false-positive behavior.

These findings provide the experimental foundation for the final Week 3 results and discussion.