
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "dataset_12000_records.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Common plotting style
sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 1. DATASET DISTRIBUTION GRAPH
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

target_column = "Readmitted_30_Days"

class_counts = df[target_column].value_counts().sort_index()
class_percentages = (
    df[target_column].value_counts(normalize=True).sort_index() * 100
)

plt.figure(figsize=(8, 5))

ax = sns.barplot(
    x=class_counts.index.astype(str),
    y=class_counts.values
)

plt.title("Target Class Distribution", fontsize=15)
plt.xlabel("Readmitted Within 30 Days")
plt.ylabel("Number of Patients")
plt.xticks([0, 1], ["Not Readmitted (0)", "Readmitted (1)"])

for i, value in enumerate(class_counts.values):
    percentage = class_percentages.iloc[i]
    ax.text(
        i,
        value + 100,
        f"{value:,}\n({percentage:.1f}%)",
        ha="center",
        fontsize=11
    )

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "target_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# --------------------------------------------------
# 2. CONFUSION MATRICES
# --------------------------------------------------

confusion_matrices = {
    "Logistic Regression": [
        [1582, 98],
        [154, 566]
    ],

    "KNN": [
        [1642, 38],
        [345, 375]
    ],

    "Decision Tree": [
        [1524, 156],
        [232, 488]
    ]
}

for model_name, matrix in confusion_matrices.items():

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Not Readmitted (0)", "Readmitted (1)"],
        yticklabels=["Not Readmitted (0)", "Readmitted (1)"],
        annot_kws={"size": 13}
    )

    plt.title(
        f"Confusion Matrix - {model_name}",
        fontsize=14
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


print("\nAll report graphs generated successfully!")

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(file.name)
