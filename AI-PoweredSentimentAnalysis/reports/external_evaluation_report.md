# External Model Evaluation Report

## 1. Dataset Information

- Dataset source: AI-generated sample reviews
- External test reviews: 60
- Overlapping reviews: 0
- External reviews used for training: No

## 2. Model Performance

- Accuracy: **70.00%**
- Weighted Precision: **0.7108**
- Weighted Recall: **0.7000**
- Weighted F1 Score: **0.6805**
- Macro F1 Score: **0.6805**
- Correct predictions: 42
- Incorrect predictions: 18

## 3. Generated Files

- external_evaluation.json
- external_predictions.csv
- external_confusion_matrix.png

## 4. Limitations

This evaluation uses AI-generated sample reviews that were not used for model training. It provides preliminary out-of-dataset validation but does not establish real-world performance. Exact review overlap was checked, but semantic similarity to training reviews may still exist. Further evaluation using independently collected customer reviews is recommended.

## 5. Preprocessing Consistency

External evaluation uses the same shared `clean_text()` function as model training and Flask API predictions.
