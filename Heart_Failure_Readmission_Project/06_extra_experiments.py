import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix
)

from config import (
    MODEL_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    LEAKAGE_REVIEW_COLUMNS
)

from utils import (
    load_dataset,
    get_train_test_data,
    make_preprocessor,
    get_cv,
    load_best
)


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "KNN": "knn.joblib",
    "Decision Tree": "decision_tree.joblib"
}


def calculate_metrics(y_true, y_pred, y_probability):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_true, y_probability
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


def find_best_threshold(model, X_train, y_train):

    oof_probabilities = cross_val_predict(
        clone(model),
        X_train,
        y_train,
        cv=get_cv(),
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    thresholds = np.arange(
        0.10,
        0.91,
        0.01
    )

    best_threshold = 0.50
    best_f2 = -1

    for threshold in thresholds:

        predictions = (
            oof_probabilities >= threshold
        ).astype(int)

        score = fbeta_score(
            y_train,
            predictions,
            beta=2,
            zero_division=0
        )

        if score > best_f2:
            best_f2 = score
            best_threshold = threshold

    return best_threshold, best_f2


def evaluate_with_threshold(
    model,
    X_test,
    y_test,
    threshold
):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities
    )

    return metrics


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = get_train_test_data(df)

    load_best()

    experiment_results = []

    loaded_models = {}

    # Load the three trained models
    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Train all models first."
            )

        loaded_models[model_name] = joblib.load(model_path)

    # Baseline and threshold experiments
    for model_name, model in loaded_models.items():

        print(f"\nRunning experiments for {model_name}...")

        # Default threshold
        baseline_metrics = evaluate_with_threshold(
            model,
            X_test,
            y_test,
            0.50
        )

        baseline_metrics["Model"] = model_name
        baseline_metrics["Strategy"] = "Default Threshold 0.50"

        experiment_results.append(baseline_metrics)

        # Threshold selection using training OOF predictions
        best_threshold, training_f2 = find_best_threshold(
            model,
            X_train,
            y_train
        )

        print(f"Best Threshold: {best_threshold:.2f}")
        print(f"Training OOF F2: {training_f2:.4f}")

        tuned_metrics = evaluate_with_threshold(
            model,
            X_test,
            y_test,
            best_threshold
        )

        tuned_metrics["Model"] = model_name
        tuned_metrics["Strategy"] = (
            f"Tuned Threshold {best_threshold:.2f}"
        )

        experiment_results.append(tuned_metrics)

    # Class-weight experiments for supported models
    weighted_models = {
        "Logistic Regression": LogisticRegression,
        "Decision Tree": DecisionTreeClassifier
    }

    for model_name, estimator_class in weighted_models.items():

        original_model = loaded_models[model_name]

        weighted_model = clone(original_model)

        weighted_model.set_params(
            model__class_weight="balanced"
        )

        print(f"\nTraining balanced {model_name}...")

        weighted_model.fit(
            X_train,
            y_train
        )

        # Evaluate balanced model with default threshold
        balanced_metrics = evaluate_with_threshold(
            weighted_model,
            X_test,
            y_test,
            0.50
        )

        balanced_metrics["Model"] = model_name
        balanced_metrics["Strategy"] = "Class Weight Balanced"

        experiment_results.append(balanced_metrics)

        # Tune threshold for balanced model using OOF predictions
        balanced_threshold, balanced_f2 = find_best_threshold(
            weighted_model,
            X_train,
            y_train
        )

        print(
            f"Balanced Model Best Threshold: "
            f"{balanced_threshold:.2f}"
        )

        print(
            f"Balanced Model Training OOF F2: "
            f"{balanced_f2:.4f}"
        )

        balanced_tuned_metrics = evaluate_with_threshold(
            weighted_model,
            X_test,
            y_test,
            balanced_threshold
        )

        balanced_tuned_metrics["Model"] = model_name
        balanced_tuned_metrics["Strategy"] = (
            f"Balanced + Tuned Threshold {balanced_threshold:.2f}"
        )

        experiment_results.append(balanced_tuned_metrics)

    # Save experiment results
    results_df = pd.DataFrame(experiment_results)

    results_df = results_df[
        [
            "Model",
            "Strategy",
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

    results_df.to_csv(
        OUTPUT_DIR / "imbalance_threshold_experiments.csv",
        index=False
    )

    print("\n========== EXPERIMENT RESULTS ==========")
    print(results_df.to_string(index=False))

    # Compare Recall across strategies
    recall_plot = results_df.pivot(
        index="Strategy",
        columns="Model",
        values="Recall"
    )

    ax = recall_plot.plot(
        kind="bar",
        figsize=(13, 6)
    )

    ax.set_title("Recall Comparison Across Experiments")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "experiment_recall_comparison.png",
        dpi=300
    )

    plt.close()

    # Leakage sensitivity experiment
    print("\n========== LEAKAGE SENSITIVITY REVIEW ==========")

    available_review_columns = [
        column
        for column in LEAKAGE_REVIEW_COLUMNS
        if column in X_train.columns
    ]

    if not available_review_columns:

        print(
            "No leakage-review columns were found. "
            "Skipping this experiment."
        )

    else:

        X_train_reduced = X_train.drop(
            columns=available_review_columns
        )

        X_test_reduced = X_test.drop(
            columns=available_review_columns
        )

        original_lr = loaded_models["Logistic Regression"]

        reduced_preprocessor = make_preprocessor(
            X_train_reduced,
            scale_numeric=True
        )

        reduced_model = clone(original_lr)

        reduced_model.set_params(
            preprocessor=reduced_preprocessor
        )

        reduced_model.fit(
            X_train_reduced,
            y_train
        )

        reduced_probabilities = reduced_model.predict_proba(
            X_test_reduced
        )[:, 1]

        reduced_predictions = (
            reduced_probabilities >= 0.50
        ).astype(int)

        reduced_metrics = calculate_metrics(
            y_test,
            reduced_predictions,
            reduced_probabilities
        )

        full_model = loaded_models["Logistic Regression"]

        full_probabilities = full_model.predict_proba(
            X_test
        )[:, 1]

        full_predictions = (
            full_probabilities >= 0.50
        ).astype(int)

        full_metrics = calculate_metrics(
            y_test,
            full_predictions,
            full_probabilities
        )

        leakage_comparison = pd.DataFrame([
            {
                "Feature Set": "All Features",
                **full_metrics
            },
            {
                "Feature Set": "Review Columns Removed",
                **reduced_metrics
            }
        ])

        leakage_comparison.to_csv(
            OUTPUT_DIR / "leakage_sensitivity_comparison.csv",
            index=False
        )

        print("\nColumns removed for sensitivity review:")
        print(available_review_columns)

        print("\nLeakage Sensitivity Results:")
        print(leakage_comparison.to_string(index=False))

    print("\nExtra experiments completed.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()