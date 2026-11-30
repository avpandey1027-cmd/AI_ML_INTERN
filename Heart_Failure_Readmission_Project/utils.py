import json
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from config import (
    DATA_PATH,
    TARGET,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    CV_FOLDS,
    OUTPUT_DIR
)


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(
            f"Target column '{TARGET}' is missing from dataset."
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"Target column '{TARGET}' contains missing values."
        )

    return df


# --------------------------------------------------
# Split Dataset
# --------------------------------------------------

def get_train_test_data(df):

    X = df.drop(
        columns=[TARGET, ID_COLUMN],
        errors="ignore"
    )

    y = df[TARGET].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Target column must contain only binary values 0 and 1."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# Create Preprocessor
# --------------------------------------------------

def make_preprocessor(X, scale_numeric=True):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    transformers = []

    if numeric_columns:
        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


# --------------------------------------------------
# Stratified Cross Validation
# --------------------------------------------------

def get_cv():

    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )


# --------------------------------------------------
# Save Best Parameters
# --------------------------------------------------

BEST_PARAMS_FILE = OUTPUT_DIR / "best_params.json"


def save_best(model_name, best_params, best_score):

    if BEST_PARAMS_FILE.exists():
        with open(BEST_PARAMS_FILE, "r", encoding="utf-8") as file:
            all_results = json.load(file)
    else:
        all_results = {}

    all_results[model_name] = {
        "best_params": best_params,
        "best_cv_roc_auc": float(best_score)
    }

    with open(BEST_PARAMS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4
        )


# --------------------------------------------------
# Load Best Parameters
# --------------------------------------------------

def load_best():

    if not BEST_PARAMS_FILE.exists():
        raise FileNotFoundError(
            "Best parameters file not found. Train the models first."
        )

    with open(BEST_PARAMS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# Convert Parameter Values to Consistent Keys
# --------------------------------------------------

def _param_key(value):

    if pd.isna(value):
        return "<NONE>"

    try:
        return format(float(value), ".15g")

    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------
# Save Hyperparameter Search Results
# --------------------------------------------------

def save_search(
    search,
    tag,
    param_col,
    order,
    title,
    xlabel
):

    results = pd.DataFrame(search.cv_results_)

    if param_col not in results.columns:
        raise ValueError(
            f"Parameter column '{param_col}' was not found."
        )

    keep_columns = [
        column
        for column in results.columns
        if column.startswith("param_")
        or column in [
            "mean_train_score",
            "mean_test_score",
            "std_test_score",
            "rank_test_score"
        ]
    ]

    results[keep_columns].sort_values(
        "rank_test_score"
    ).to_csv(
        OUTPUT_DIR / f"{tag}_search_results.csv",
        index=False
    )

    results["_param_key"] = results[param_col].map(
        _param_key
    )

    selected_rows = []

    for requested_value in order:

        requested_key = _param_key(requested_value)

        subset = results[
            results["_param_key"] == requested_key
        ]

        if subset.empty:
            raise ValueError(
                f"Requested value {requested_value!r} "
                f"was not found in {param_col}."
            )

        best_row = subset.loc[
            subset["mean_test_score"].idxmax()
        ]

        selected_rows.append(best_row)

    best_results = pd.DataFrame(selected_rows)

    best_results.to_csv(
        OUTPUT_DIR / f"{tag}_parameter_summary.csv",
        index=False
    )

    # Plot hyperparameter performance
    import matplotlib.pyplot as plt

    labels = [
        "None" if pd.isna(value) else str(value)
        for value in best_results[param_col]
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        labels,
        best_results["mean_test_score"],
        marker="o"
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Mean Cross-Validation ROC-AUC")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{tag}_parameter_plot.png",
        dpi=300
    )

    plt.close()