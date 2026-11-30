import joblib

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

from config import MODEL_DIR, RANDOM_STATE
from utils import (
    load_dataset,
    get_train_test_data,
    make_preprocessor,
    get_cv,
    save_best,
    save_search
)


def main():

    df = load_dataset()

    X_train, X_test, y_train, y_test = get_train_test_data(df)

    preprocessor = make_preprocessor(
        X_train,
        scale_numeric=False
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    param_grid = {
        "model__max_depth": [
            3,
            5,
            7,
            10,
            None
        ],
        "model__min_samples_split": [
            2,
            5,
            10
        ],
        "model__min_samples_leaf": [
            1,
            2,
            5
        ]
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=get_cv(),
        n_jobs=-1,
        return_train_score=True,
        refit=True
    )

    print("\nTraining Decision Tree...")

    search.fit(
        X_train,
        y_train
    )

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV ROC-AUC:")
    print(search.best_score_)

    save_best(
        "Decision Tree",
        search.best_params_,
        search.best_score_
    )

    save_search(
        search=search,
        tag="decision_tree",
        param_col="param_model__max_depth",
        order=[3, 5, 7, 10, None],
        title="Decision Tree Hyperparameter Tuning",
        xlabel="Maximum Tree Depth"
    )

    model_path = MODEL_DIR / "decision_tree.joblib"

    joblib.dump(
        search.best_estimator_,
        model_path
    )

    print(f"\nModel saved at: {model_path}")
    print("\nDecision Tree training completed.")


if __name__ == "__main__":
    main()