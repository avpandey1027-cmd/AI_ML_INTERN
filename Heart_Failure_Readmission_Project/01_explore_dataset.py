import matplotlib.pyplot as plt
import seaborn as sns

from config import OUTPUT_DIR, TARGET, ID_COLUMN
from utils import load_dataset


def main():

    df = load_dataset()

    print("\n========== DATASET OVERVIEW ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst Five Records:")
    print(df.head())

    print("\nDataset Information:")
    df.info()

    print("\nStatistical Summary:")
    print(df.describe(include="all").T)

    print("\nMissing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0])

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print(df[TARGET].value_counts())

    print("\nTarget Percentage:")
    print(
        df[TARGET].value_counts(normalize=True).mul(100).round(2)
    )

    # Target distribution plot
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x=TARGET
    )

    plt.title("30-Day Readmission Distribution")
    plt.xlabel("Readmitted Within 30 Days")
    plt.ylabel("Number of Patients")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "target_distribution.png",
        dpi=300
    )

    plt.close()

    # Numeric feature correlation
    numeric_columns = df.drop(
        columns=[TARGET, ID_COLUMN],
        errors="ignore"
    ).select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        correlation_data = df[
            numeric_columns + [TARGET]
        ]

        plt.figure(figsize=(14, 10))

        sns.heatmap(
            correlation_data.corr(),
            cmap="coolwarm",
            center=0,
            annot=False
        )

        plt.title("Numerical Feature Correlation")
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "correlation_heatmap.png",
            dpi=300
        )

        plt.close()

    # Save dataset summary
    summary = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    summary.to_csv(
        OUTPUT_DIR / "dataset_summary.csv",
        index=False
    )

    print("\nExploratory Data Analysis completed.")
    print(f"Output files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    import pandas as pd
    main()