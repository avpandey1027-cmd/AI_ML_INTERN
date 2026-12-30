# Model Evaluation Report

## 1. Dataset Overview

- Original dataset rows: **10,000**
- Original unique reviews: **300**
- Repeated review entries: **9,700**
- Duplicate rows removed after preprocessing: **9,700**
- Missing rows removed: **0**
- Empty rows removed: **0**
- Invalid rows removed: **0**
- Conflicting review texts: **0**
- Conflicting rows removed: **0**
- Final cleaned dataset rows: **300**

## 2. Dataset Limitations

The original dataset contains repeated review texts. Duplicate reviews were removed after text preprocessing and before splitting the dataset into training and testing sets. Reviews with conflicting sentiment labels were also excluded.

High evaluation scores may result from repetitive or templated review patterns and may not represent real-world performance. Independent external validation is recommended.

## 3. Sentiment Distribution

- Negative: 100
- Neutral: 100
- Positive: 100

## 4. Train-Test Split

- Split ratio: **80/20**
- Training samples: **240**
- Testing samples: **60**
- Random state: **42**
- Stratified sampling: **Yes**
- Overlapping reviews: **0**

## 5. Final Model Performance

- Final model: **TF-IDF + Logistic Regression**
- Best parameters: `{'classifier__C': 0.5}`
- Accuracy: **1.0000**
- Weighted precision: **1.0000**
- Weighted recall: **1.0000**
- Weighted F1: **1.0000**
- Macro F1: **1.0000**
- Best 3-fold CV Macro F1: **0.9792**

## 6. Model Comparison

| Model | 3-fold CV Macro F1 | Test Accuracy | Test Macro F1 |
|---|---:|---:|---:|
| Logistic Regression | 0.9750 | 1.0000 | 1.0000 |
| Linear SVM | 0.9791 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes | 0.9751 | 1.0000 | 1.0000 |

## 7. Generated Visualizations

- `confusion_matrix.png`
- `dataset_distribution.png`

## 8. External Validation

External evaluation is performed separately using `python backend/evaluate_external.py`. See `external_evaluation_report.md` after running the external evaluation script.

## 9. Preprocessing Consistency

Training, external evaluation and Flask API predictions use the same `clean_text()` function defined in `backend/preprocessing.py`.

## 10. Conclusion

The sentiment classification pipeline uses TF-IDF feature extraction and Logistic Regression to classify reviews into Negative, Neutral and Positive sentiment categories. Duplicate removal reduces the risk of identical review leakage. However, additional diverse training data and independent testing are needed to establish real-world generalization.

Report generated using `python backend/train.py`.
