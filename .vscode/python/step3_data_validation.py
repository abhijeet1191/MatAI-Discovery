import pandas as pd
import numpy as np
from pathlib import Path
from pymatgen.core import Composition

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_CANDIDATES = [
    BASE_DIR / "matbench_expt_gap.csv",
    BASE_DIR / "data" / "matbench_expt_gap.csv",
    BASE_DIR / "data" / "matai_features.csv"
]

DATA_PATH = next(
    (path for path in DATA_CANDIDATES if path.exists()),
    None
)

TARGET = "gap expt"

print("=" * 65)
print("MAT AI DISCOVERY - SCIENTIFIC DATA VALIDATION")
print("=" * 65)


if DATA_PATH is None:
    raise FileNotFoundError(
        "Dataset not found. Check project data folder."
    )

df = pd.read_csv(DATA_PATH)

print("\n1. DATASET INFORMATION")

print("Dataset Path:", DATA_PATH)
print("Dataset Shape:", df.shape)
print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))


print("\n2. COLUMN VALIDATION")

required_columns = ["composition", TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

print("Required columns found successfully.")


print("\n3. DUPLICATE VALIDATION")

print(
    "Exact Duplicate Rows:",
    df.duplicated().sum()
)

print(
    "Duplicate Chemical Compositions:",
    df["composition"].duplicated().sum()
)


print("\n4. CHEMICAL FORMULA VALIDATION")

def validate_formula(value):

    if pd.isna(value):
        return None

    try:
        composition = Composition(str(value))

        if composition.num_atoms <= 0:
            return None

        return composition.reduced_formula

    except Exception:
        return None


df["reduced_formula"] = df["composition"].apply(
    validate_formula
)

invalid_formulas = df["reduced_formula"].isna().sum()

print("Invalid Chemical Formulas:", invalid_formulas)

print(
    "Duplicate Reduced Compositions:",
    df["reduced_formula"].dropna().duplicated().sum()
)


print("\n5. CONFLICTING BAND GAP VALIDATION")

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

valid_target_df = df.dropna(
    subset=["reduced_formula", TARGET]
)

grouped = valid_target_df.groupby(
    "reduced_formula"
)[TARGET]

target_variation = grouped.nunique()

conflicting = target_variation[
    target_variation > 1
]

print(
    "Compositions With Different Band Gap Values:",
    len(conflicting)
)

if not conflicting.empty:
    print("\nExamples:")
    print(conflicting.head(10))


print("\n6. MISSING VALUE VALIDATION")

print("Missing Values Per Column:")

print(df.isnull().sum())

print(
    "\nTotal Missing Values:",
    df.isnull().sum().sum()
)


print("\n7. INFINITE VALUE VALIDATION")

infinite_mask = np.isinf(
    df[TARGET].dropna().to_numpy()
)

print(
    "Infinite Target Values:",
    infinite_mask.sum()
)


print("\n8. ZERO BAND GAP VALIDATION")

zero_count = (df[TARGET] == 0).sum()

zero_percentage = (
    zero_count / len(df)
) * 100 if len(df) else 0

print("Zero Band Gap Values:", zero_count)

print(
    "Zero Band Gap Percentage:",
    round(zero_percentage, 4), "%"
)


print("\nZERO BAND GAP MATERIAL INVESTIGATION")

zero_materials = df[df[TARGET] == 0]

print("Total Zero Records:", len(zero_materials))

print("\nFirst 20 Zero Band Gap Materials:")

print(
    zero_materials[
        ["composition", TARGET, "reduced_formula"]
    ].head(20).to_string(index=False)
)

print("\nNon-Zero Band Gap Statistics:")

non_zero = df.loc[df[TARGET] > 0, TARGET]

print(non_zero.describe())

print("\n9. NEGATIVE BAND GAP VALIDATION")

negative_count = (df[TARGET] < 0).sum()

print(
    "Negative Band Gap Values:",
    negative_count
)


print("\n10. TARGET STATISTICS")

print("Minimum:", df[TARGET].min())
print("Maximum:", df[TARGET].max())
print("Mean:", df[TARGET].mean())
print("Median:", df[TARGET].median())
print("Standard Deviation:", df[TARGET].std())


print("\n" + "=" * 65)
print("SCIENTIFIC DATA VALIDATION SUMMARY")
print("=" * 65)

print("Dataset Shape:", df.shape)

print("Invalid Formulas:", invalid_formulas)

print("Duplicate Rows:", df.duplicated().sum())

print("Missing Target Values:", df[TARGET].isna().sum())

print("Infinite Target Values:", infinite_mask.sum())

print("Zero Band Gap Values:", zero_count)

print("Negative Band Gap Values:", negative_count)

print("Conflicting Compositions:", len(conflicting))

print("\nDATA VALIDATION COMPLETED")

print("=" * 65)