import joblib

from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

from config import MODEL_DIR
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
                KNeighborsClassifier(
                    metric="minkowski",
                    p=2
                )
            )
        ]
    )

    param_grid = {
        "model__n_neighbors": [
    3, 5, 7, 9, 11, 15, 21, 31,
    51, 75, 100, 125, 150, 200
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

    print("\nTraining K-Nearest Neighbors...")

    search.fit(
        X_train,
        y_train
    )

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV ROC-AUC:")
    print(search.best_score_)

    save_best(
        "KNN",
        search.best_params_,
        search.best_score_
    )

    save_search(
        search=search,
        tag="knn",
        param_col="param_model__n_neighbors",
        order=[3, 5, 7, 9, 11, 15, 21, 31, 51, 75],
        title="KNN Hyperparameter Tuning",
        xlabel="Number of Neighbors"
    )

    model_path = MODEL_DIR / "knn.joblib"

    joblib.dump(
        search.best_estimator_,
        model_path
    )

    print(f"\nModel saved at: {model_path}")
    print("\nKNN training completed.")


if __name__ == "__main__":
    main()