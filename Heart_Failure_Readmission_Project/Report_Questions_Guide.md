# Report Questions Guide
## Heart Failure 30-Day Readmission Prediction

### Q1. What is the objective of this project?

The objective of this project is to develop machine learning classification models to predict whether a heart failure patient will be readmitted to the hospital within 30 days.

The project compares Logistic Regression, K-Nearest Neighbors, and Decision Tree algorithms to identify the best-performing model.

### Q2. What type of machine learning problem is this?

This is a supervised binary classification problem because the dataset contains a labeled target variable named `Readmitted_30_Days`.

The target variable has two classes:

- 0: Patient was not readmitted within 30 days.
- 1: Patient was readmitted within 30 days.

### Q3. Describe the dataset used in this project.

The dataset contains 12,000 records and 36 columns.

It contains patient-related information, medical history, clinical measurements, hospital admission information, and the target variable.

The target column is `Readmitted_30_Days`.

The target distribution is:

- Class 0: 8,400 records (70%).
- Class 1: 3,600 records (30%).

### Q4. What did you find during Exploratory Data Analysis?

Exploratory Data Analysis was performed to understand the dataset structure and identify data quality issues.

The following observations were made:

- Total records: 12,000.
- Total columns: 36.
- Missing values: None found.
- Duplicate rows: 0.
- Class 0: 8,400 records.
- Class 1: 3,600 records.

The target distribution indicates a moderate class imbalance because the number of non-readmitted patients is higher than the number of readmitted patients.

### Q5. What preprocessing techniques were used?

The following preprocessing techniques were applied:

1. The target variable was separated from the input features.
2. The `Patient_ID` column was excluded because it is an identifier.
3. Median imputation was used for numerical features.
4. Most-frequent imputation was used for categorical features.
5. One-Hot Encoding was applied to categorical features.
6. StandardScaler was used for numerical features in Logistic Regression and KNN.
7. Numerical scaling was not applied to Decision Tree.

Preprocessing was performed inside Scikit-learn pipelines to ensure that transformations were fitted using the training data within each cross-validation fold.

### Q6. How was the dataset divided into training and testing sets?

The dataset was divided into:

- Training Set: 80%.
- Testing Set: 20%.

A stratified train-test split was used to maintain the original target class distribution in both sets.

The random state was set to 42 to make the experiment reproducible.

### Q7. Which machine learning algorithms were implemented?

Three machine learning classification algorithms were implemented.

**1. Logistic Regression**

Logistic Regression is a supervised classification algorithm that estimates the probability of a binary outcome.

**2. K-Nearest Neighbors (KNN)**

KNN is a distance-based classification algorithm that predicts a class using the nearest training observations.

**3. Decision Tree**

Decision Tree is a tree-based classification algorithm that makes predictions using a sequence of feature-based decisions.

### Q8. How was hyperparameter tuning performed?

GridSearchCV was used for hyperparameter tuning with 5-fold Stratified Cross-Validation.

ROC-AUC was selected as the scoring metric.

The best hyperparameters were:

| Model | Best Hyperparameters |
|---|---|
| Logistic Regression | C = 1 |
| KNN | n_neighbors = 125 |
| Decision Tree | max_depth = 5, min_samples_leaf = 5, min_samples_split = 2 |

The best cross-validation ROC-AUC scores were:

| Model | Best CV ROC-AUC |
|---|---:|
| Logistic Regression | 0.9522 |
| KNN | 0.9309 |
| Decision Tree | 0.8820 |

These are the best results within the tested hyperparameter grids.

### Q9. Which evaluation metrics were used?

The following evaluation metrics were used:

**Accuracy:** Measures the proportion of total predictions that are correct.

**Precision:** Measures the proportion of predicted positive cases that are actually positive.

**Recall:** Measures the proportion of actual positive cases correctly identified by the model.

**F1-score:** Represents the harmonic mean of Precision and Recall.

**ROC-AUC:** Measures the ability of a model to distinguish between the two classes across different classification thresholds.

**Confusion Matrix:** Displays True Positives, True Negatives, False Positives, and False Negatives.

### Q10. Compare the performance of all three models.

The following results were obtained on the test dataset using the default threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8950 | 0.8524 | 0.7861 | 0.8179 | 0.9562 |
| KNN | 0.8404 | 0.9080 | 0.5208 | 0.6620 | 0.9330 |
| Decision Tree | 0.8383 | 0.7578 | 0.6778 | 0.7155 | 0.8907 |

**Observation:**

Logistic Regression achieved the highest Accuracy, F1-score, and ROC-AUC.

KNN achieved the highest Precision, while Logistic Regression achieved the highest Recall at the default threshold.

Therefore, Logistic Regression was the best overall model in this comparison.

### Q11. Did the models show overfitting or underfitting?

Training F1-score and cross-validation F1-score were compared to examine generalization.

| Model | Train F1 | CV F1 | F1 Gap |
|---|---:|---:|---:|
| Logistic Regression | 0.8180 | 0.8130 | 0.0051 |
| KNN | 0.6545 | 0.6510 | 0.0035 |
| Decision Tree | 0.7272 | 0.6969 | 0.0303 |

The F1 gaps were relatively small for all three models.

No large train-validation F1 gap was detected in this comparison. However, this comparison alone does not prove that a model is completely free from overfitting or underfitting.

### Q12. How did you handle class imbalance and what was the effect of threshold tuning?

Two techniques were investigated to improve the identification of readmitted patients.

**A. Class Weight Balancing**

The `class_weight="balanced"` option was tested with Logistic Regression and Decision Tree.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression (Balanced) | 0.8808 | 0.7640 | 0.8722 | 0.8145 |
| Decision Tree (Balanced) | 0.8175 | 0.6647 | 0.7903 | 0.7221 |

Class weighting increased Recall compared with the corresponding default-threshold models.

However, Precision and Accuracy decreased.

**B. Classification Threshold Tuning**

The default threshold of 0.50 was compared with a tuned threshold.

The threshold was selected by maximizing F2-score using out-of-fold predicted probabilities from the training dataset.

The test dataset was not used for threshold selection.

| Model | Selected Threshold | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.13 | 0.8204 | 0.6332 | 0.9542 | 0.7612 |
| KNN | 0.16 | 0.8121 | 0.6295 | 0.9083 | 0.7436 |
| Decision Tree | 0.12 | 0.7275 | 0.5262 | 0.9208 | 0.6697 |

Threshold tuning improved Recall for all three models.

However, Precision and Accuracy decreased because the models classified more patients as positive.

This experiment demonstrates the trade-off between detecting more readmissions and generating additional false-positive predictions.

### Q13. What was the purpose of the feature-removal sensitivity analysis?

A sensitivity analysis was performed by removing the following columns:

- `Length_of_Stay`
- `ICU_Admission`
- `Emergency_Admission`

The Logistic Regression model was evaluated using all features and then using the reduced feature set.

| Feature Set | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| All Features | 0.8950 | 0.8524 | 0.7861 | 0.8179 | 0.9562 |
| Review Columns Removed | 0.8546 | 0.7894 | 0.7028 | 0.7436 | 0.9187 |

**Observation:**

The model performance decreased after removing the three columns.

This indicates that these features contribute useful predictive information to the current model.

However, this experiment does not prove that the features are data leakage. Their suitability depends on the intended prediction time and whether the information would be available at that time.

### Q14. What is the final conclusion of the project?

The project successfully implemented and compared three machine learning classification algorithms for predicting 30-day heart failure readmission.

Logistic Regression achieved the best overall test performance at the default classification threshold of 0.50.

Its performance was:

- Accuracy: 89.50%.
- Precision: 85.24%.
- Recall: 78.61%.
- F1-score: 81.79%.
- ROC-AUC: 95.62%.

Additional experiments showed that class weighting and threshold tuning can improve Recall, but they can also increase False Positives and reduce Precision.

Therefore, the selection of a model and classification threshold should depend on the importance of identifying readmitted patients and the cost of false-positive predictions.

This project is an educational machine learning exercise and is not a clinically validated medical decision-making system.

---

## Graphs and Results to Include in the Final Report

The following generated graphs should be included in the project report:

1. Target Distribution: `target_distribution.png`
2. Correlation Heatmap: `correlation_heatmap.png`
3. Logistic Regression Confusion Matrix: `logistic_regression_confusion_matrix.png`
4. KNN Confusion Matrix: `knn_confusion_matrix.png`
5. Decision Tree Confusion Matrix: `decision_tree_confusion_matrix.png`
6. Logistic Regression Parameter Plot: `logistic_regression_parameter_plot.png`
7. KNN Parameter Plot: `knn_parameter_plot.png`
8. Decision Tree Parameter Plot: `decision_tree_parameter_plot.png`
9. Model Metric Comparison: `model_metric_comparison.png`
10. ROC Curve Comparison: `roc_curve_comparison.png`
11. Experiment Recall Comparison: `experiment_recall_comparison.png`

## Important CSV Files

The following CSV files contain the numerical results:

- `dataset_summary.csv`
- `model_comparison.csv`
- `train_test_comparison.csv`
- `imbalance_threshold_experiments.csv`
- `leakage_sensitivity_comparison.csv`

## GitHub Repository

GitHub Repository Link: https://github.com/avpandey1027-cmd/AI_ML_INTERN.git

## Author

Abhinav Pandey