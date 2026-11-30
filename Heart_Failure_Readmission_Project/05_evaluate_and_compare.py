import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from sklearn.model_selection import cross_validate

from config import MODEL_DIR, OUTPUT_DIR
from utils import (
    load_dataset,
    get_train_test_data,
    get_cv
)


MODELS = {
    "Logistic Regression": "logistic_regression.joblib",
    "KNN": "knn.joblib",
    "Decision Tree": "decision_tree.joblib"
}


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, y_probability
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = get_train_test_data(df)

    all_metrics = []
    train_test_results = []

    plt.figure(figsize=(8, 7))

    for model_name, filename in MODELS.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Train all models before evaluation."
            )

        model = joblib.load(model_path)

        print(f"\nEvaluating {model_name}...")

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics["Model"] = model_name
        all_metrics.append(metrics)

        print(pd.Series(metrics))

        # Confusion matrix
        y_pred = model.predict(X_test)

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Readmitted", "Readmitted"],
            yticklabels=["Not Readmitted", "Readmitted"]
        )

        plt.title(f"{model_name} Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()

        safe_name = model_name.lower().replace(" ", "_")

        plt.savefig(
            OUTPUT_DIR / f"{safe_name}_confusion_matrix.png",
            dpi=300
        )

        plt.close()

        # ROC curve
        y_probability = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(
            y_test,
            y_probability
        )

        plt.figure(1)

        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {metrics['ROC-AUC']:.3f})"
        )

        # Train and test performance using fixed selected parameters
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=get_cv(),
            scoring={
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc"
            },
            return_train_score=True,
            n_jobs=-1
        )

        train_f1 = scores["train_f1"].mean()
        cv_f1 = scores["test_f1"].mean()

        train_test_results.append({
            "Model": model_name,
            "Train F1": train_f1,
            "CV F1": cv_f1,
            "F1 Gap": train_f1 - cv_f1
        })

    # Save metrics
    metrics_df = pd.DataFrame(all_metrics)

    metrics_df = metrics_df[
        [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
            "TN",
            "FP",
            "FN",
            "TP"
        ]
    ]

    metrics_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(metrics_df.to_string(index=False))

    # Metric comparison plot
    plot_df = metrics_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    ]

    ax = plot_df.plot(
        kind="bar",
        figsize=(11, 6)
    )

    ax.set_title("Model Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_metric_comparison.png",
        dpi=300
    )

    plt.close()

    # ROC curve plot
    plt.figure(1)

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "roc_curve_comparison.png",
        dpi=300
    )

    plt.close()

    # Train-test comparison
    generalization_df = pd.DataFrame(train_test_results)

    generalization_df.to_csv(
        OUTPUT_DIR / "train_test_comparison.csv",
        index=False
    )

    print("\n========== TRAIN-CV COMPARISON ==========")
    print(generalization_df.to_string(index=False))

    for _, row in generalization_df.iterrows():

        gap = row["F1 Gap"]

        if gap > 0.10:
            diagnosis = "Possible overfitting"
        elif gap < -0.05:
            diagnosis = "Check model and validation stability"
        else:
            diagnosis = "No large F1 gap detected"

        print(f"{row['Model']}: {diagnosis}")

    print("\nEvaluation completed.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()