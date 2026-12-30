
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# STEP 1: Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_PATH = BASE_DIR / "evaluation" / "dataset_analysis.csv"

OUTPUT_DIR = BASE_DIR / "evaluation"

# STEP 2: Load dataset analysis

df = pd.read_csv(REPORT_PATH)

# STEP 3: Display category distribution

distribution = df.pivot(
    index="Category",
    columns="Split",
    values="Valid Images"
).fillna(0)

print("\nDataset Distribution:")
print(distribution)

# STEP 4: Plot category distribution

distribution.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

plt.title("Flower Dataset Distribution")
plt.xlabel("Flower Categories")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.legend(title="Dataset Split")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "dataset_distribution.png",
    dpi=300
)

plt.show()

# STEP 5: Plot total images per split

split_totals = df.groupby("Split")["Valid Images"].sum()

plt.figure(figsize=(8, 5))

plt.pie(
    split_totals,
    labels=split_totals.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Dataset Split Percentage")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "dataset_split_percentage.png",
    dpi=300
)

plt.show()

print("\nVisualizations saved successfully!")
