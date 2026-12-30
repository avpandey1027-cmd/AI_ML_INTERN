
"""Train, compare, tune and serialize the sentiment classifier."""

from pathlib import Path
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    train_test_split
)

from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

if __package__:
    from .preprocessing import clean_text
else:
    from preprocessing import clean_text


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "reviews.csv"

MODEL_DIR = ROOT / "models"

REPORT_DIR = ROOT / "reports"

CLASSES = ["Negative", "Neutral", "Positive"]

RANDOM_STATE = 42

TEST_SIZE = 0.2

CV_FOLDS = 3


# ==================== DATA PREPARATION ====================

def prepare_dataset():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {"review_text", "sentiment"}

    if not required_columns.issubset(df.columns):

        raise ValueError(
            f"Dataset must contain columns: "
            f"{sorted(required_columns)}"
        )

    # Original dataset statistics
    original_rows = len(df)

    original_unique_reviews = df["review_text"].nunique()

    original_duplicate_reviews = (
        df["review_text"].dropna().duplicated().sum()
    )

    # Remove missing values
    df = df.dropna(
        subset=["review_text", "sentiment"]
    ).copy()

    missing_rows_removed = original_rows - len(df)

    # Apply shared text preprocessing
    df["review_text"] = df["review_text"].map(clean_text)

    # Remove empty reviews
    before_empty_removal = len(df)

    df = df[
        df["review_text"].str.len() > 0
    ].copy()

    empty_rows_removed = (
        before_empty_removal - len(df)
    )

    # Normalize sentiment labels
    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    # Remove invalid sentiment labels
    before_invalid_removal = len(df)

    df = df[
        df["sentiment"].isin(CLASSES)
    ].copy()

    invalid_rows_removed = (
        before_invalid_removal - len(df)
    )

    # Identify conflicting sentiment labels
    sentiment_counts = (
        df.groupby("review_text")["sentiment"].nunique()
    )

    conflicting_reviews = sentiment_counts[
        sentiment_counts > 1
    ].index

    # Remove conflicting reviews
    before_conflict_removal = len(df)

    df = df[
        ~df["review_text"].isin(conflicting_reviews)
    ].copy()

    conflicting_rows_removed = (
        before_conflict_removal - len(df)
    )

    # Remove duplicate reviews after preprocessing
    before_duplicate_removal = len(df)

    df = df.drop_duplicates(
        subset=["review_text"]
    ).reset_index(drop=True)

    duplicate_rows_removed = (
        before_duplicate_removal - len(df)
    )

    # Validate sentiment classes
    if df.empty or set(df["sentiment"]) != set(CLASSES):

        raise ValueError(
            "Dataset must contain all three sentiment classes."
        )

    class_distribution = {
        label: int((df["sentiment"] == label).sum())
        for label in CLASSES
    }

    # Dataset statistics
    dataset_stats = {
        "original_dataset_rows": int(original_rows),

        "original_unique_reviews": int(
            original_unique_reviews
        ),

        "repeated_review_entries": int(
            original_duplicate_reviews
        ),

        "missing_rows_removed": int(
            missing_rows_removed
        ),

        "empty_rows_removed": int(
            empty_rows_removed
        ),

        "invalid_rows_removed": int(
            invalid_rows_removed
        ),

        "conflicting_review_texts": int(
            len(conflicting_reviews)
        ),

        "conflicting_rows_removed": int(
            conflicting_rows_removed
        ),

        "duplicate_rows_removed": int(
            duplicate_rows_removed
        ),

        "dataset_rows_used": int(len(df)),

        "class_distribution": class_distribution
    }

    # Display dataset information
    print("\n========== DATASET INFORMATION ==========")

    print(f"Original dataset rows: {original_rows:,}")

    print(
        f"Original unique reviews: "
        f"{original_unique_reviews:,}"
    )

    print(
        f"Repeated review entries: "
        f"{original_duplicate_reviews:,}"
    )

    print(f"Missing rows removed: {missing_rows_removed}")

    print(f"Empty rows removed: {empty_rows_removed}")

    print(f"Invalid rows removed: {invalid_rows_removed}")

    print(
        f"Conflicting review texts: "
        f"{len(conflicting_reviews)}"
    )

    print(
        f"Conflicting rows removed: "
        f"{conflicting_rows_removed}"
    )

    print(
        f"Duplicate rows removed: "
        f"{duplicate_rows_removed:,}"
    )

    print(f"Final cleaned dataset rows: {len(df):,}")

    print("\nSentiment Distribution:")

    print(df["sentiment"].value_counts())

    print("=========================================\n")

    return df, dataset_stats


# ==================== MODEL PIPELINE ====================

def create_pipeline(classifier):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=50000
            )
        ),
        (
            "classifier",
            classifier
        )
    ])


# ==================== MAIN TRAINING ====================

def main():

    started = time.time()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prepare dataset
    df, dataset_stats = prepare_dataset()

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"],
        df["sentiment"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["sentiment"]
    )

    # Validate cross-validation sample count
    if y_train.value_counts().min() < CV_FOLDS:

        raise ValueError(
            "Insufficient training samples for cross-validation."
        )

    # Check identical review leakage
    overlapping_reviews = set(X_train).intersection(
        set(X_test)
    )

    if overlapping_reviews:

        raise ValueError(
            "Data leakage detected between training "
            "and testing sets."
        )

    print("========== DATASET SPLIT ==========")

    print(f"Training samples: {len(X_train)}")

    print(f"Testing samples: {len(X_test)}")

    print(
        f"Overlapping reviews: "
        f"{len(overlapping_reviews)}"
    )

    print("===================================\n")

    # Define candidate models
    candidates = {

        "Logistic Regression": create_pipeline(
            LogisticRegression(
                max_iter=1200,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        ),

        "Linear SVM": create_pipeline(
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        ),

        "Multinomial Naive Bayes": create_pipeline(
            MultinomialNB()
        )
    }

    comparisons = []

    # ==================== MODEL COMPARISON ====================

    print("========== MODEL COMPARISON ==========\n")

    for name, model in candidates.items():

        print(f"Training {name}...")

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring="f1_macro",
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        test_accuracy = accuracy_score(
            y_test,
            predictions
        )

        test_f1_macro = precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )[2]

        comparisons.append({
            "model": name,
            "cv_f1_macro": float(scores.mean()),
            "test_accuracy": float(test_accuracy),
            "test_f1_macro": float(test_f1_macro)
        })

        print(f"CV Macro F1: {scores.mean():.4f}")

        print(f"Test Accuracy: {test_accuracy:.4f}")

        print(f"Test Macro F1: {test_f1_macro:.4f}")

        print()

    # ==================== HYPERPARAMETER TUNING ====================

    print("========== HYPERPARAMETER TUNING ==========\n")

    parameter_grid = {
        "classifier__C": [0.5, 1.0, 2.0]
    }

    tuned = GridSearchCV(
        estimator=candidates["Logistic Regression"],
        param_grid=parameter_grid,
        cv=CV_FOLDS,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
        verbose=0
    )

    tuned.fit(X_train, y_train)

    final_model = tuned.best_estimator_

    print(f"Best parameters: {tuned.best_params_}")

    print(f"Best CV Macro F1: {tuned.best_score_:.4f}")

    # ==================== FINAL MODEL EVALUATION ====================

    predictions = final_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    macro_f1 = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )[2]

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    # ==================== SAVE MODEL ====================

    model_path = MODEL_DIR / "sentiment_pipeline.joblib"

    joblib.dump(
        final_model,
        model_path,
        compress=3
    )

    print(f"\nModel saved at: {model_path}")

    # ==================== SAVE METRICS ====================

    metrics = {

        **dataset_stats,

        "train_rows": int(len(X_train)),

        "test_rows": int(len(X_test)),

        "overlapping_reviews": int(
            len(overlapping_reviews)
        ),

        "accuracy": float(accuracy),

        "precision_weighted": float(precision),

        "recall_weighted": float(recall),

        "f1_weighted": float(f1),

        "f1_macro": float(macro_f1),

        "cv_f1_macro": float(tuned.best_score_),

        "best_parameters": tuned.best_params_,

        "classes": CLASSES,

        "model": "TF-IDF + Logistic Regression",

        "comparison": comparisons,

        "classification_report": report,

        "confusion_matrix": cm.tolist(),

        "confusion_matrix_labels": CLASSES
    }

    metrics_path = REPORT_DIR / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    # ==================== CONFUSION MATRIX ====================

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.xlabel("Predicted Label")

    plt.ylabel("True Label")

    plt.title("Sentiment Analysis - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    # ==================== DATASET DISTRIBUTION GRAPH ====================

    distribution = (
        df["sentiment"]
        .value_counts()
        .reindex(CLASSES)
    )

    plt.figure(figsize=(7, 5))

    plt.bar(
        distribution.index,
        distribution.values,
        color=["#ef4444", "#94a3b8", "#22c55e"]
    )

    plt.title("Cleaned Dataset Sentiment Distribution")

    plt.xlabel("Sentiment")

    plt.ylabel("Number of Reviews")

    for index, count in enumerate(distribution.values):

        plt.text(
            index,
            count,
            str(count),
            ha="center",
            va="bottom"
        )

    plt.ylim(
        0,
        max(distribution.values) * 1.15
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "dataset_distribution.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    # ==================== EVALUATION REPORT ====================

    comparison_table = "\n".join(
        f"| {row['model']} | "
        f"{row['cv_f1_macro']:.4f} | "
        f"{row['test_accuracy']:.4f} | "
        f"{row['test_f1_macro']:.4f} |"
        for row in comparisons
    )

    evaluation_report = (
        "# Model Evaluation Report\n\n"

        "## 1. Dataset Overview\n\n"

        f"- Original dataset rows: "
        f"**{dataset_stats['original_dataset_rows']:,}**\n"

        f"- Original unique reviews: "
        f"**{dataset_stats['original_unique_reviews']:,}**\n"

        f"- Repeated review entries: "
        f"**{dataset_stats['repeated_review_entries']:,}**\n"

        f"- Duplicate rows removed after preprocessing: "
        f"**{dataset_stats['duplicate_rows_removed']:,}**\n"

        f"- Missing rows removed: "
        f"**{dataset_stats['missing_rows_removed']}**\n"

        f"- Empty rows removed: "
        f"**{dataset_stats['empty_rows_removed']}**\n"

        f"- Invalid rows removed: "
        f"**{dataset_stats['invalid_rows_removed']}**\n"

        f"- Conflicting review texts: "
        f"**{dataset_stats['conflicting_review_texts']}**\n"

        f"- Conflicting rows removed: "
        f"**{dataset_stats['conflicting_rows_removed']}**\n"

        f"- Final cleaned dataset rows: "
        f"**{len(df):,}**\n\n"

        "## 2. Dataset Limitations\n\n"

        "The original dataset contains repeated review texts. "
        "Duplicate reviews were removed after text preprocessing "
        "and before splitting the dataset into training and "
        "testing sets. Reviews with conflicting sentiment labels "
        "were also excluded.\n\n"

        "High evaluation scores may result from repetitive "
        "or templated review patterns and may not represent "
        "real-world performance. Independent external "
        "validation is recommended.\n\n"

        "## 3. Sentiment Distribution\n\n"

        f"- Negative: "
        f"{dataset_stats['class_distribution']['Negative']}\n"

        f"- Neutral: "
        f"{dataset_stats['class_distribution']['Neutral']}\n"

        f"- Positive: "
        f"{dataset_stats['class_distribution']['Positive']}\n\n"

        "## 4. Train-Test Split\n\n"

        "- Split ratio: **80/20**\n"

        f"- Training samples: **{len(X_train)}**\n"

        f"- Testing samples: **{len(X_test)}**\n"

        f"- Random state: **{RANDOM_STATE}**\n"

        "- Stratified sampling: **Yes**\n"

        f"- Overlapping reviews: "
        f"**{len(overlapping_reviews)}**\n\n"

        "## 5. Final Model Performance\n\n"

        "- Final model: **TF-IDF + Logistic Regression**\n"

        f"- Best parameters: `{tuned.best_params_}`\n"

        f"- Accuracy: **{accuracy:.4f}**\n"

        f"- Weighted precision: **{precision:.4f}**\n"

        f"- Weighted recall: **{recall:.4f}**\n"

        f"- Weighted F1: **{f1:.4f}**\n"

        f"- Macro F1: **{macro_f1:.4f}**\n"

        f"- Best 3-fold CV Macro F1: "
        f"**{tuned.best_score_:.4f}**\n\n"

        "## 6. Model Comparison\n\n"

        "| Model | 3-fold CV Macro F1 | "
        "Test Accuracy | Test Macro F1 |\n"

        "|---|---:|---:|---:|\n"

        + comparison_table +

        "\n\n"

        "## 7. Generated Visualizations\n\n"

        "- `confusion_matrix.png`\n"

        "- `dataset_distribution.png`\n\n"

        "## 8. External Validation\n\n"

        "External evaluation is performed separately using "
        "`python backend/evaluate_external.py`. "
        "See `external_evaluation_report.md` after running "
        "the external evaluation script.\n\n"

        "## 9. Preprocessing Consistency\n\n"

        "Training, external evaluation and Flask API predictions "
        "use the same `clean_text()` function defined in "
        "`backend/preprocessing.py`.\n\n"

        "## 10. Conclusion\n\n"

        "The sentiment classification pipeline uses "
        "TF-IDF feature extraction and Logistic Regression "
        "to classify reviews into Negative, Neutral and "
        "Positive sentiment categories. Duplicate removal "
        "reduces the risk of identical review leakage. "
        "However, additional diverse training data and "
        "independent testing are needed to establish "
        "real-world generalization.\n\n"

        "Report generated using `python backend/train.py`.\n"
    )

    report_path = REPORT_DIR / "evaluation_report.md"

    report_path.write_text(
        evaluation_report,
        encoding="utf-8"
    )

    # ==================== FINAL OUTPUT ====================

    print("\n========== FINAL MODEL PERFORMANCE ==========")

    print(f"Accuracy: {accuracy:.4f}")

    print(f"Weighted Precision: {precision:.4f}")

    print(f"Weighted Recall: {recall:.4f}")

    print(f"Weighted F1 Score: {f1:.4f}")

    print(f"Macro F1 Score: {macro_f1:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("Confusion Matrix:\n")

    print(cm)

    print("\n========== GENERATED FILES ==========")

    print(f"Model: {model_path}")

    print(f"Metrics: {metrics_path}")

    print(f"Report: {report_path}")

    print(
        f"Confusion Matrix: "
        f"{REPORT_DIR / 'confusion_matrix.png'}"
    )

    print(
        f"Dataset Graph: "
        f"{REPORT_DIR / 'dataset_distribution.png'}"
    )

    print(
        f"\nTraining completed in "
        f"{time.time() - started:.2f} seconds."
    )

    print("\nTraining completed successfully!")


if __name__ == "__main__":

    main()
