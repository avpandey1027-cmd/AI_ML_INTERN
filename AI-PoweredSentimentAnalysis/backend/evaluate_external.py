
"""Evaluate the trained sentiment model on an external test dataset."""

from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

if __package__:
    from .preprocessing import clean_text
else:
    from preprocessing import clean_text


# ==================== CONFIGURATION ====================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"

EXTERNAL_DATA_PATH = ROOT / "data" / "external_test.csv"

ORIGINAL_DATA_PATH = ROOT / "data" / "reviews.csv"

REPORT_DIR = ROOT / "reports"

CLASSES = ["Negative", "Neutral", "Positive"]


# ==================== MAIN EVALUATION ====================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Check required files
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Run backend/train.py first."
        )

    if not EXTERNAL_DATA_PATH.exists():

        raise FileNotFoundError(
            "External test dataset not found."
        )

    if not ORIGINAL_DATA_PATH.exists():

        raise FileNotFoundError(
            "Original dataset not found."
        )

    # Load trained model
    print("\nLoading trained sentiment model...")

    model = joblib.load(MODEL_PATH)

    # Load external dataset
    print("Loading external test dataset...")

    df = pd.read_csv(EXTERNAL_DATA_PATH)

    required_columns = {"review_text", "sentiment"}

    if not required_columns.issubset(df.columns):

        raise ValueError(
            "External dataset must contain "
            "review_text and sentiment."
        )

    original_external_rows = len(df)

    # Remove missing values
    df = df.dropna(
        subset=["review_text", "sentiment"]
    ).copy()

    # Preserve original review text
    df["original_review"] = df["review_text"]

    # Apply shared text preprocessing
    df["review_text"] = df["review_text"].map(clean_text)

    # Normalize sentiment labels
    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    # Remove empty and invalid reviews
    df = df[
        (df["review_text"].str.len() > 0)
        & df["sentiment"].isin(CLASSES)
    ].copy()

    # Check conflicting sentiment labels
    conflicts = (
        df.groupby("review_text")["sentiment"].nunique()
    )

    if (conflicts > 1).any():

        raise ValueError(
            "External dataset contains "
            "conflicting sentiment labels."
        )

    # Remove duplicate external reviews
    df = df.drop_duplicates(
        subset=["review_text"]
    ).reset_index(drop=True)

    # Check overlap with original dataset
    original_df = pd.read_csv(ORIGINAL_DATA_PATH)

    original_reviews = set(
        original_df["review_text"]
        .dropna()
        .map(clean_text)
    )

    overlap = df["review_text"].isin(original_reviews)

    if overlap.any():

        print("\nOverlapping reviews:")

        print(
            df.loc[
                overlap,
                "original_review"
            ].to_string(index=False)
        )

        raise ValueError(
            f"{overlap.sum()} external reviews overlap with "
            "the original dataset. Replace these reviews."
        )

    # Validate sentiment classes
    if df.empty or set(df["sentiment"]) != set(CLASSES):

        raise ValueError(
            "External dataset must contain "
            "all three sentiment classes."
        )

    print("\n========== EXTERNAL DATASET ==========")

    print(
        f"Original external rows: "
        f"{original_external_rows}"
    )

    print(f"Valid unique external rows: {len(df)}")

    print(f"Overlapping reviews: {overlap.sum()}")

    print("\nSentiment Distribution:")

    print(df["sentiment"].value_counts())

    # ==================== PREDICTIONS ====================

    print("\nGenerating predictions...")

    predictions = model.predict(
        df["review_text"]
    )

    probabilities = model.predict_proba(
        df["review_text"]
    )

    df["predicted_sentiment"] = predictions

    df["confidence"] = probabilities.max(axis=1)

    df["correct_prediction"] = (
        df["sentiment"] == df["predicted_sentiment"]
    )

    # ==================== EVALUATION METRICS ====================

    accuracy = accuracy_score(
        df["sentiment"],
        predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            df["sentiment"],
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    macro_f1 = precision_recall_fscore_support(
        df["sentiment"],
        predictions,
        average="macro",
        zero_division=0
    )[2]

    cm = confusion_matrix(
        df["sentiment"],
        predictions,
        labels=CLASSES
    )

    report = classification_report(
        df["sentiment"],
        predictions,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    correct_predictions = int(
        df["correct_prediction"].sum()
    )

    incorrect_predictions = (
        len(df) - correct_predictions
    )

    # ==================== SAVE METRICS ====================

    metrics = {

        "dataset_source": "AI-generated sample reviews",

        "external_test_rows": int(len(df)),

        "overlapping_reviews": int(overlap.sum()),

        "correct_predictions": correct_predictions,

        "incorrect_predictions": incorrect_predictions,

        "accuracy": float(accuracy),

        "precision_weighted": float(precision),

        "recall_weighted": float(recall),

        "f1_weighted": float(f1),

        "f1_macro": float(macro_f1),

        "classification_report": report,

        "confusion_matrix": cm.tolist(),

        "confusion_matrix_labels": CLASSES
    }

    metrics_path = REPORT_DIR / "external_evaluation.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    # ==================== SAVE PREDICTIONS ====================

    predictions_path = (
        REPORT_DIR / "external_predictions.csv"
    )

    df[
        [
            "original_review",
            "sentiment",
            "predicted_sentiment",
            "confidence",
            "correct_prediction"
        ]
    ].to_csv(
        predictions_path,
        index=False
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

    plt.title("External Test - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "external_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    # ==================== MARKDOWN REPORT ====================

    markdown_report = (
        "# External Model Evaluation Report\n\n"

        "## 1. Dataset Information\n\n"

        "- Dataset source: AI-generated sample reviews\n"

        f"- External test reviews: {len(df)}\n"

        f"- Overlapping reviews: {overlap.sum()}\n"

        "- External reviews used for training: No\n\n"

        "## 2. Model Performance\n\n"

        f"- Accuracy: **{accuracy:.2%}**\n"

        f"- Weighted Precision: **{precision:.4f}**\n"

        f"- Weighted Recall: **{recall:.4f}**\n"

        f"- Weighted F1 Score: **{f1:.4f}**\n"

        f"- Macro F1 Score: **{macro_f1:.4f}**\n"

        f"- Correct predictions: {correct_predictions}\n"

        f"- Incorrect predictions: {incorrect_predictions}\n\n"

        "## 3. Generated Files\n\n"

        "- external_evaluation.json\n"

        "- external_predictions.csv\n"

        "- external_confusion_matrix.png\n\n"

        "## 4. Limitations\n\n"

        "This evaluation uses AI-generated sample reviews that "
        "were not used for model training. It provides preliminary "
        "out-of-dataset validation but does not establish real-world "
        "performance. Exact review overlap was checked, but semantic "
        "similarity to training reviews may still exist. Further "
        "evaluation using independently collected customer reviews "
        "is recommended.\n\n"

        "## 5. Preprocessing Consistency\n\n"

        "External evaluation uses the same shared `clean_text()` "
        "function as model training and Flask API predictions.\n"
    )

    (
        REPORT_DIR / "external_evaluation_report.md"
    ).write_text(
        markdown_report,
        encoding="utf-8"
    )

    # ==================== TERMINAL OUTPUT ====================

    print("\n========== EXTERNAL MODEL PERFORMANCE ==========")

    print(f"Total reviews: {len(df)}")

    print(f"Correct predictions: {correct_predictions}")

    print(f"Incorrect predictions: {incorrect_predictions}")

    print(f"\nAccuracy: {accuracy:.4f}")

    print(f"Weighted Precision: {precision:.4f}")

    print(f"Weighted Recall: {recall:.4f}")

    print(f"Weighted F1 Score: {f1:.4f}")

    print(f"Macro F1 Score: {macro_f1:.4f}")

    print("\nClassification Report:\n")

    print(
        classification_report(
            df["sentiment"],
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:\n")

    print(cm)

    print("\n========== INCORRECT PREDICTIONS ==========\n")

    incorrect = df[
        ~df["correct_prediction"]
    ]

    if incorrect.empty:

        print("No incorrect predictions found.")

    else:

        print(
            incorrect[
                [
                    "original_review",
                    "sentiment",
                    "predicted_sentiment"
                ]
            ].to_string(index=False)
        )

    print("\n========== GENERATED FILES ==========")

    print("external_evaluation.json")

    print("external_predictions.csv")

    print("external_confusion_matrix.png")

    print("external_evaluation_report.md")

    print("\nExternal evaluation completed successfully!")


if __name__ == "__main__":

    main()
