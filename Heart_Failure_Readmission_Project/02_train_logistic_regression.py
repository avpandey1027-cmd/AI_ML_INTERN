import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from config import MODEL_DIR, OUTPUT_DIR, RANDOM_STATE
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
        scale_numeric=True
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=3000,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    param_grid = {
        "model__C": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100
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

    print("\nTraining Logistic Regression...")

    search.fit(
        X_train,
        y_train
    )

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV ROC-AUC:")
    print(search.best_score_)

    save_best(
        "Logistic Regression",
        search.best_params_,
        search.best_score_
    )

    save_search(
        search=search,
        tag="logistic_regression",
        param_col="param_model__C",
        order=[0.001, 0.01, 0.1, 1, 10, 100],
        title="Logistic Regression Hyperparameter Tuning",
        xlabel="Regularization Parameter C"
    )

    model_path = MODEL_DIR / "logistic_regression.joblib"

    joblib.dump(
        search.best_estimator_,
        model_path
    )

    print(f"\nModel saved at: {model_path}")
    print("\nLogistic Regression training completed.")


if __name__ == "__main__":
    main()