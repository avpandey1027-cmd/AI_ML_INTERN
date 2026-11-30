# Heart Failure 30-Day Readmission Prediction

## 1. Project Overview

Heart Failure 30-Day Readmission Prediction is a machine learning classification project that predicts whether a heart failure patient will be readmitted to the hospital within 30 days.

The project implements and compares three machine learning algorithms:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree

The main objective is to evaluate model performance, identify the best-performing model, and investigate techniques to improve the identification of patients at risk of readmission.

## 2. Project Objectives

- Explore and understand the heart failure dataset.
- Perform data preprocessing and feature transformation.
- Build three machine learning classification models.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate models using multiple classification metrics.
- Compare model performance and generalization.
- Investigate class imbalance using class weighting.
- Experiment with classification threshold tuning.
- Perform a feature-removal sensitivity analysis.

## 3. Dataset Information

The dataset contains 12,000 patient records and 36 columns.

| Dataset Property | Value |
|---|---|
| Total Records | 12,000 |
| Total Columns | 36 |
| Target Variable | Readmitted_30_Days |
| Class 0 | 8,400 (70%) |
| Class 1 | 3,600 (30%) |
| Missing Values | None found |
| Duplicate Rows | 0 |

### Target Variable

The target column is `Readmitted_30_Days`.

- 0: Patient was not readmitted within 30 days.
- 1: Patient was readmitted within 30 days.

The `Patient_ID` column is excluded from model training because it is an identifier rather than a predictive feature.

## 4. Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- UV
- Git
- GitHub

## 5. Data Preprocessing

The following preprocessing techniques were used:

1. Separated the target variable from the input features.
2. Excluded the `Patient_ID` column.
3. Used median imputation for numerical features.
4. Used most-frequent imputation for categorical features.
5. Applied One-Hot Encoding to categorical features.
6. Applied StandardScaler to numerical features for Logistic Regression and KNN.
7. Used an unscaled numerical feature pipeline for Decision Tree.

All preprocessing steps were included in Scikit-learn pipelines to help prevent data leakage during cross-validation.

## 6. Train-Test Split

The dataset was divided into:

- Training Set: 80%
- Testing Set: 20%

A stratified train-test split was used to preserve the class distribution.

Random State: 42

The test dataset was kept separate from hyperparameter tuning and threshold selection.

## 7. Machine Learning Algorithms

### 7.1 Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of a binary outcome.

It was implemented with L2 regularization and different values of the regularization parameter C.

### 7.2 K-Nearest Neighbors (KNN)

KNN is a distance-based classification algorithm that predicts a class using the nearest training observations.

StandardScaler was used because distance-based algorithms are sensitive to differences in feature scales.

### 7.3 Decision Tree

Decision Tree is a tree-based classification algorithm that makes predictions using a sequence of feature-based decisions.

Numerical scaling was not required for this model.

## 8. Hyperparameter Tuning

GridSearchCV with 5-fold Stratified Cross-Validation was used for hyperparameter tuning.

ROC-AUC was used as the scoring metric.

### Best Hyperparameters

| Model | Best Hyperparameters |
|---|---|
| Logistic Regression | C = 1 |
| KNN | n_neighbors = 125 |
| Decision Tree | max_depth = 5, min_samples_leaf = 5, min_samples_split = 2 |

### Best Cross-Validation ROC-AUC

| Model | Best CV ROC-AUC |
|---|---:|
| Logistic Regression | 0.9522 |
| KNN | 0.9309 |
| Decision Tree | 0.8820 |

These values represent the best results within the tested hyperparameter grids.

## 9. Model Evaluation Metrics

The following metrics were used:

- **Accuracy:** Measures the proportion of correct predictions.
- **Precision:** Measures how many predicted positive cases were actually positive.
- **Recall:** Measures how many actual positive cases were correctly identified.
- **F1-score:** Harmonic mean of Precision and Recall.
- **ROC-AUC:** Measures the ability of a model to distinguish between the two classes across different classification thresholds.
- **Confusion Matrix:** Shows True Positives, True Negatives, False Positives, and False Negatives.

## 10. Model Performance Comparison

The following results were obtained on the test dataset using the default classification threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8950 | 0.8524 | 0.7861 | 0.8179 | 0.9562 |
| KNN | 0.8404 | 0.9080 | 0.5208 | 0.6620 | 0.9330 |
| Decision Tree | 0.8383 | 0.7578 | 0.6778 | 0.7155 | 0.8907 |

### Best Performing Model

Logistic Regression achieved the best overall test performance among the three models.

It achieved:

- Accuracy: 89.50%
- Precision: 85.24%
- Recall: 78.61%
- F1-score: 81.79%
- ROC-AUC: 95.62%

KNN achieved the highest Precision, while Logistic Regression achieved the highest Recall at the default threshold.

## 11. Confusion Matrix Results

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 1582 | 98 | 154 | 566 |
| KNN | 1642 | 38 | 345 | 375 |
| Decision Tree | 1524 | 156 | 232 | 488 |

Where:

- TN: True Negative
- FP: False Positive
- FN: False Negative
- TP: True Positive

In this project, False Negatives represent patients who were actually readmitted but were predicted as not readmitted.

## 12. Overfitting and Generalization Analysis

Training F1-score and cross-validation F1-score were compared using the selected model parameters.

| Model | Train F1 | CV F1 | F1 Gap |
|---|---:|---:|---:|
| Logistic Regression | 0.8180 | 0.8130 | 0.0051 |
| KNN | 0.6545 | 0.6510 | 0.0035 |
| Decision Tree | 0.7272 | 0.6969 | 0.0303 |

The differences between training and cross-validation F1-scores were relatively small. No large train-validation F1 gap was detected in this comparison.

## 13. Additional Experiments

### 13.1 Classification Threshold Tuning

The default classification threshold is 0.50.

An additional experiment was performed to select a threshold by maximizing the F2-score using out-of-fold predicted probabilities from the training data.

The test dataset was not used to select the threshold.

| Model | Selected Threshold | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.13 | 0.8204 | 0.6332 | 0.9542 | 0.7612 |
| KNN | 0.16 | 0.8121 | 0.6295 | 0.9083 | 0.7436 |
| Decision Tree | 0.12 | 0.7275 | 0.5262 | 0.9208 | 0.6697 |

Threshold tuning increased Recall but reduced Precision and Accuracy.

This demonstrates the trade-off between identifying more actual readmissions and generating additional false-positive predictions.

### 13.2 Class Weight Balancing

The `class_weight="balanced"` option was tested with Logistic Regression and Decision Tree.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression (Balanced) | 0.8808 | 0.7640 | 0.8722 | 0.8145 |
| Decision Tree (Balanced) | 0.8175 | 0.6647 | 0.7903 | 0.7221 |

Class weighting increased Recall for both models compared with their corresponding default-threshold results.

However, Precision and Accuracy decreased.

### 13.3 Leakage Sensitivity Analysis

A feature-removal sensitivity experiment was performed by removing the following columns:

- Length_of_Stay
- ICU_Admission
- Emergency_Admission

| Feature Set | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| All Features | 0.8950 | 0.8524 | 0.7861 | 0.8179 | 0.9562 |
| Review Columns Removed | 0.8546 | 0.7894 | 0.7028 | 0.7436 | 0.9187 |

Model performance decreased after removing these features.

This experiment measures the influence of these columns on model performance. It does not establish that these columns are definitely data leakage. Their suitability depends on when the prediction is made and when the information becomes available.

## 14. Conclusion

The project successfully implemented and evaluated three machine learning classification algorithms for predicting 30-day heart failure readmission.

Logistic Regression achieved the best overall performance using the default classification threshold of 0.50, with 89.50% Accuracy, 81.79% F1-score, and 95.62% ROC-AUC.

Additional experiments showed that class weighting and threshold tuning can improve Recall, but may also increase False Positives and reduce Precision.

Therefore, model selection and threshold selection should consider the relative importance of identifying readmitted patients and avoiding false alarms.

This project is an educational machine learning exercise and is not a clinically validated medical decision-making system.

## 15. Project Structure

```text
Heart_Failure_Readmission_Project/
│
├── data/
│   └── dataset_12000_records.csv
│
├── models/
│   ├── logistic_regression.joblib
│   ├── knn.joblib
│   └── decision_tree.joblib
│
├── outputs/
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── knn_confusion_matrix.png
│   ├── decision_tree_confusion_matrix.png
│   ├── logistic_regression_parameter_plot.png
│   ├── knn_parameter_plot.png
│   ├── decision_tree_parameter_plot.png
│   ├── model_metric_comparison.png
│   ├── roc_curve_comparison.png
│   ├── experiment_recall_comparison.png
│   ├── model_comparison.csv
│   ├── train_test_comparison.csv
│   ├── imbalance_threshold_experiments.csv
│   └── leakage_sensitivity_comparison.csv
│
├── config.py
├── utils.py
├── 01_explore_dataset.py
├── 02_train_logistic_regression.py
├── 03_train_knn.py
├── 04_train_decision_tree.py
├── 05_evaluate_and_compare.py
├── 06_extra_experiments.py
├── requirements.txt
├── README.md
└── REPORT_QUESTIONS_GUIDE.md
```

## 16. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/avpandey1027-cmd/AI_ML_INTERN.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Heart_Failure_Readmission_Project
```

### Step 3: Create a Virtual Environment

```bash
uv venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
uv pip install -r requirements.txt
```

### Step 5: Run the Project

Run the Python scripts in the following order:

```bash
python 01_explore_dataset.py
python 02_train_logistic_regression.py
python 03_train_knn.py
python 04_train_decision_tree.py
python 05_evaluate_and_compare.py
python 06_extra_experiments.py
```

**Important:** Place the dataset file at `data/dataset_12000_records.csv` before executing the scripts.

## 17. GitHub Repository

**Repository Link:** https://github.com/avpandey1027-cmd/AI_ML_INTERN.git

## 18. Author

**Abhinav Pandey**

Machine Learning Project

