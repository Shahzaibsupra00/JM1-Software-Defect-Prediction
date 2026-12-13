# State-of-the-Art (SOTA) Comparison

## 1. Introduction

This section compares the performance of the proposed XGBoost-based software defect prediction model with a published research study that evaluated the NASA PROMISE JM1 dataset.

The purpose of this comparison is to provide research context for the experimental results. The published result is used as a reference benchmark and is not treated as a directly equivalent experiment because the datasets and evaluation protocols differ.

## 2. Published Research Reference

**Paper:** A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction

**Authors:** Arvind Kumar Gangwar, Sandeep Kumar, and Alok Mishra

**Publication:** Applied Sciences, 2021, Volume 11, Issue 14, Article 6663

**DOI:** https://doi.org/10.3390/app11146663

The study investigated concept drift detection and adaptation in software defect prediction. It evaluated paired learners, including Paired Learner Random Forest (PL-RF), on the NASA JM1 dataset.

The paper reported a ROC-AUC of 0.8716 for PL-RF at a window size of 100. Its corresponding basic Random Forest ROC-AUC was 0.8356.

## 3. Performance Comparison

| Evaluation | Model | ROC-AUC |
|---|---|---:|
| Published study | Basic Random Forest | 0.8356 |
| Published study | Paired Learner Random Forest (window size 100) | 0.8716 |
| This project — Week 1 | Baseline XGBoost | 0.7195 |
| This project — Week 3 | Tuned XGBoost | 0.7190 |

## 4. Dataset and Experimental Differences

The published study reported 9,593 JM1 modules, including 1,760 faulty modules.

In this project, the JM1 dataset was obtained from OpenML (dataset ID 1053, version 1). The downloaded dataset contained 10,885 records. After removing 1,973 duplicate records, 8,912 records remained.

The project used a stratified 80:20 training and testing split with random state 42. Model development and hyperparameter selection were performed using the training partition. The final evaluation used the held-out test partition.

The published study used a window-based paired learner approach to detect and adapt to concept drift. Its experimental protocol therefore differs from the fixed train-test evaluation and XGBoost hyperparameter tuning used in this project.

## 5. Discussion

The final tuned XGBoost model achieved a test ROC-AUC of 0.7190. This is lower than the published PL-RF reference score of 0.8716.

However, the difference should not be interpreted as a controlled comparison of the two algorithms. The studies differ in dataset sample counts, data preparation, model architecture, and evaluation methodology.

The final XGBoost result was also very close to the initial baseline ROC-AUC of 0.7195. This indicates that the hyperparameter search produced only a marginal change in ROC-AUC on the project's holdout evaluation.

Consequently, the published PL-RF score provides useful research context, but it does not establish that PL-RF would achieve the same score on this project's exact processed dataset and split.

## 6. Conclusion

The published study reported a ROC-AUC of 0.8716 for Paired Learner Random Forest on JM1, while this project achieved a ROC-AUC of 0.7190 using the final tuned XGBoost model.

The results demonstrate that the proposed experimental implementation provides a reproducible XGBoost baseline and tuning workflow, while also revealing opportunities for improving defect detection. A controlled comparison using the same dataset version, preprocessing, split strategy, and evaluation protocol would be required to establish a fair performance comparison.

## Reference

Gangwar, A. K., Kumar, S., & Mishra, A. (2021). A Paired Learner-Based Approach for Concept Drift Detection and Adaptation in Software Defect Prediction. *Applied Sciences, 11*(14), 6663. https://doi.org/10.3390/app11146663