import pandas as pd
import numpy as np

from pathlib import Path
from pymatgen.core import Composition

BASE_DIR = Path(__file__).resolve().parents[2]

OOF_PATH = BASE_DIR / "results" / "oof_error_analysis.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("Loading OOF error analysis...")

df = pd.read_csv(OOF_PATH)

df["Absolute Error"] = (
    df["Actual Band Gap"] -
    df["OOF Predicted Band Gap"]
).abs()

df["Prediction Difference"] = (
    df["OOF Predicted Band Gap"] -
    df["Actual Band Gap"]
)

print("\n========== FORMULA VALIDATION ==========")

validity = []
element_counts = []

for formula in df["Composition"]:

    try:
        comp = Composition(str(formula))

        validity.append(True)
        element_counts.append(len(comp.elements))

    except Exception:
        validity.append(False)
        element_counts.append(np.nan)

df["Formula Valid"] = validity
df["Number of Elements"] = element_counts

print("Total Materials:", len(df))
print("Valid Formulas:", sum(validity))
print("Invalid Formulas:", len(validity) - sum(validity))

print("\n========== HIGH ERROR MATERIALS ==========")

high_error = df[df["Absolute Error"] > 2].copy()

print("Materials with Error > 2 eV:", len(high_error))
print("Valid High Error Formulas:",
      high_error["Formula Valid"].sum())
print("Invalid High Error Formulas:",
      (~high_error["Formula Valid"]).sum())

high_error.to_csv(
    RESULTS_DIR / "high_error_materials.csv",
    index=False
)

print("\n========== PREDICTION BIAS ==========")

underestimated = (
    df["Prediction Difference"] < 0
).sum()

overestimated = (
    df["Prediction Difference"] > 0
).sum()

exact = (
    df["Prediction Difference"] == 0
).sum()

print("Underestimated Materials:", underestimated)
print("Overestimated Materials:", overestimated)
print("Exact Predictions:", exact)

print("\n========== BAND GAP RANGE ANALYSIS ==========")

bins = [-0.001, 0, 1, 3, 5, 8, np.inf]

labels = [
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

df["Band Gap Group"] = pd.cut(
    df["Actual Band Gap"],
    bins=bins,
    labels=labels
)

range_results = (
    df.groupby("Band Gap Group", observed=False)
    .agg(
        Samples=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        RMSE=("Absolute Error",
              lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .reset_index()
)

print(range_results.to_string(index=False))

range_results.to_csv(
    RESULTS_DIR / "band_gap_range_analysis.csv",
    index=False
)

print("\n========== ELEMENT COUNT ANALYSIS ==========")

element_results = (
    df.dropna(subset=["Number of Elements"])
    .groupby("Number of Elements")
    .agg(
        Samples=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        RMSE=("Absolute Error",
              lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .reset_index()
)

print(element_results.to_string(index=False))

element_results.to_csv(
    RESULTS_DIR / "element_count_error_analysis.csv",
    index=False
)

print("\n========== HIGH BAND GAP MATERIALS ==========")

extreme = df[
    df["Actual Band Gap"] >= 8
].sort_values(
    "Absolute Error",
    ascending=False
)

print(
    extreme[
        [
            "Composition",
            "Actual Band Gap",
            "OOF Predicted Band Gap",
            "Absolute Error"
        ]
    ].head(20).to_string(index=False)
)

extreme.to_csv(
    RESULTS_DIR / "high_band_gap_investigation.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "high_error_investigation_full.csv",
    index=False
)

print("\nHIGH ERROR INVESTIGATION COMPLETED!")
print("All investigation files saved in results folder.")