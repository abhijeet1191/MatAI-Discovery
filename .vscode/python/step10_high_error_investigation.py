import json
import warnings
import numpy as np

import pandas as pd

from pathlib import Path
from datetime import datetime
from pymatgen.core import Composition

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]

OOF_PATH = BASE_DIR / "results" / "oof_error_analysis.csv"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HIGH_ERROR_THRESHOLD = 2.0

EXTREME_GAP_THRESHOLD = 8.0

HIGH_ERROR_PATH = RESULTS_DIR / "high_error_materials.csv"

FORMULA_PATH = RESULTS_DIR / "formula_parsing_analysis.csv"

RANGE_PATH = RESULTS_DIR / "band_gap_range_analysis.csv"

ELEMENT_PATH = RESULTS_DIR / "element_count_error_analysis.csv"

EXTREME_PATH = RESULTS_DIR / "high_band_gap_investigation.csv"

BIAS_PATH = RESULTS_DIR / "high_error_prediction_bias.csv"

FULL_PATH = RESULTS_DIR / "high_error_investigation_full.csv"

AUDIT_PATH = RESULTS_DIR / "step10_investigation_audit.json"


print("\n" + "=" * 55)

print("STEP 10 - HIGH ERROR MATERIAL INVESTIGATION")

print("=" * 55)


print("\nLoading OOF Error Analysis...")

if not OOF_PATH.exists():

    raise FileNotFoundError(
        f"Required file not found: {OOF_PATH}"
    )

df = pd.read_csv(OOF_PATH)

print("Original Dataset Shape:", df.shape)

print("\n========== DATA VALIDATION ==========")

required_columns = [

    "Composition",

    "Reduced Formula",

    "Actual Band Gap",

    "OOF Predicted Band Gap"

]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )


df["Actual Band Gap"] = pd.to_numeric(
    df["Actual Band Gap"],
    errors="coerce"
)

df["OOF Predicted Band Gap"] = pd.to_numeric(
    df["OOF Predicted Band Gap"],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_mask = (

    df["Composition"].notna()

    & df["Reduced Formula"].notna()

    & df["Actual Band Gap"].notna()

    & df["OOF Predicted Band Gap"].notna()

)

removed_rows = int((~valid_mask).sum())

df = df.loc[valid_mask].copy()

df.reset_index(drop=True, inplace=True)

if df.empty:

    raise ValueError(
        "No valid records available for investigation."
    )


print("Removed Invalid Rows:", removed_rows)

print("Final Dataset Shape:", df.shape)

print("Total Valid Samples:", len(df))

print("\n========== ERROR CALCULATION ==========")

df["Error"] = (

    df["Actual Band Gap"]

    - df["OOF Predicted Band Gap"]

)

df["Absolute Error"] = np.abs(
    df["Error"]
)

df["Squared Error"] = (
    df["Error"] ** 2
)

df["Prediction Difference"] = (

    df["OOF Predicted Band Gap"]

    - df["Actual Band Gap"]

)

df["Prediction Status"] = np.select(

    [

        df["Prediction Difference"] < 0,

        df["Prediction Difference"] > 0

    ],

    [

        "Underprediction",

        "Overprediction"

    ],

    default="Exact Prediction"

)

print("Error Calculation Completed.")

print("High Error Threshold:", HIGH_ERROR_THRESHOLD, "eV")


print("\n========== FORMULA PARSING ANALYSIS ==========")

parseable = []

element_counts = []

formula_errors = []

normalized_formulas = []

for formula in df["Composition"]:

    try:

        comp = Composition(str(formula))

        if len(comp.elements) == 0:

            raise ValueError(
                "Formula contains no elements."
            )

        parseable.append(True)

        element_counts.append(
            len(comp.elements)
        )

        normalized_formulas.append(
            comp.reduced_formula
        )

        formula_errors.append("")

    except Exception as error:

        parseable.append(False)

        element_counts.append(np.nan)

        normalized_formulas.append("")

        formula_errors.append(
            str(error)
        )


df["Formula Parseable"] = parseable

df["Number of Elements"] = element_counts

df["Normalized Formula"] = normalized_formulas

df["Formula Parsing Error"] = formula_errors


total_materials = len(df)

parseable_count = int(
    df["Formula Parseable"].sum()
)

unparseable_count = (
    total_materials - parseable_count
)

print("Total Materials:", total_materials)

print("Parseable Formulas:", parseable_count)

print("Unparseable Formulas:", unparseable_count)

print(
    "Formula Parseability:",
    round(parseable_count / total_materials * 100, 2),
    "%"
)


print("\n========== HIGH ERROR MATERIALS ==========")

high_error = df[
    df["Absolute Error"] > HIGH_ERROR_THRESHOLD
].copy()

print(
    "Materials with Error >",
    HIGH_ERROR_THRESHOLD,
    "eV:",
    len(high_error)
)

print(
    "Parseable High Error Formulas:",
    int(high_error["Formula Parseable"].sum())
)

print(
    "Unparseable High Error Formulas:",
    int((~high_error["Formula Parseable"]).sum())
)

high_error = high_error.sort_values(
    "Absolute Error",
    ascending=False
)

high_error.to_csv(
    HIGH_ERROR_PATH,
    index=False
)

print("\n========== FORMULA PARSING SUMMARY ==========")

formula_summary = (

    df.groupby(
        "Formula Parseable"
    )

    .agg(

        Samples=("Composition", "count"),

        Mean_Absolute_Error=("Absolute Error", "mean"),

        Maximum_Absolute_Error=("Absolute Error", "max")

    )

    .reset_index()

)

formula_summary["Formula Parseable"] = (

    formula_summary["Formula Parseable"]

    .map({

        True: "Parseable",

        False: "Unparseable"

    })

)

print(
    formula_summary.to_string(index=False)
)

formula_summary.to_csv(
    FORMULA_PATH,
    index=False
)


print("\n========== PREDICTION BIAS ==========")

bias_results = []

for status, group_df in df.groupby(
    "Prediction Status"
):

    bias_results.append({

        "Prediction Status": status,

        "Samples": len(group_df),

        "Percentage": (
            len(group_df) / len(df)
        ) * 100,

        "Mean Absolute Error": group_df[
            "Absolute Error"
        ].mean(),

        "Mean Prediction Difference": group_df[
            "Prediction Difference"
        ].mean()

    })


bias_df = pd.DataFrame(
    bias_results
)

print(
    bias_df.to_string(index=False)
)

bias_df.to_csv(
    BIAS_PATH,
    index=False
)

print("\n========== BAND GAP RANGE ANALYSIS ==========")

bins = [
    -np.inf,
    0,
    1,
    3,
    5,
    8,
    np.inf

]

labels = [
    "Negative",
    "Zero-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

df["Band Gap Group"] = pd.cut(

    df["Actual Band Gap"],

    bins=bins,

    labels=labels,

    right=False

)


range_results = []

for group_name, group_df in df.groupby(
    "Band Gap Group",
    observed=False
):

    if group_df.empty:

        continue

    actual = group_df["Actual Band Gap"]

    predicted = group_df["OOF Predicted Band Gap"]

    range_results.append({

        "Band Gap Group": str(group_name),

        "Samples": len(group_df),

        "MAE": group_df["Absolute Error"].mean(),

        "RMSE": np.sqrt(
            group_df["Squared Error"].mean()
        ),

        "Maximum Error": group_df[
            "Absolute Error"
        ].max()

    })


range_df = pd.DataFrame(
    range_results
)

print(
    range_df.to_string(index=False)
)

range_df.to_csv(
    RANGE_PATH,
    index=False
)


print("\n========== ELEMENT COUNT ANALYSIS ==========")

element_df = df.dropna(
    subset=["Number of Elements"]
).copy()

element_results = (

    element_df.groupby(
        "Number of Elements"
    )

    .agg(

        Samples=("Absolute Error", "count"),

        MAE=("Absolute Error", "mean"),

        RMSE=(

            "Squared Error",

            lambda x: np.sqrt(x.mean())

        ),

        Maximum_Error=("Absolute Error", "max")

    )

    .reset_index()

)

print(
    element_results.to_string(index=False)
)

element_results.to_csv(
    ELEMENT_PATH,
    index=False
)


print("\n========== HIGH BAND GAP MATERIALS ==========")

extreme = df[
    df["Actual Band Gap"] >= EXTREME_GAP_THRESHOLD
].copy()

extreme = extreme.sort_values(
    "Absolute Error",
    ascending=False
)

print(
    "Materials with Actual Band Gap >=",
    EXTREME_GAP_THRESHOLD,
    "eV:",
    len(extreme)
)

print("\nTop 20 Extreme Band Gap Materials:")

print(

    extreme[

        [

            "Composition",

            "Reduced Formula",

            "Actual Band Gap",

            "OOF Predicted Band Gap",

            "Absolute Error",

            "Prediction Status"

        ]

    ]

    .head(20)

    .to_string(index=False)

)

extreme.to_csv(
    EXTREME_PATH,
    index=False
)


print("\n========== TOP 20 WORST MATERIALS ==========")

top_worst = df.nlargest(
    20,
    "Absolute Error"
)

print(

    top_worst[

        [

            "Composition",

            "Actual Band Gap",

            "OOF Predicted Band Gap",

            "Absolute Error",

            "Prediction Status"

        ]

    ].to_string(index=False)

)


df.to_csv(
    FULL_PATH,
    index=False
)

print("\nComplete Investigation Saved.")


audit = {

    "step": "Step 10 - High Error Material Investigation",

    "status": "SUCCESS",

    "total_samples": int(len(df)),

    "removed_invalid_rows": removed_rows,

    "high_error_threshold": HIGH_ERROR_THRESHOLD,

    "high_error_materials": int(len(high_error)),

    "extreme_band_gap_threshold": EXTREME_GAP_THRESHOLD,

    "extreme_band_gap_materials": int(len(extreme)),

    "parseable_formulas": parseable_count,

    "unparseable_formulas": unparseable_count,

    "formula_parseability_percentage": round(

        parseable_count / total_materials * 100,

        2

    ),

    "mean_absolute_error": float(
        df["Absolute Error"].mean()
    ),

    "maximum_absolute_error": float(
        df["Absolute Error"].max()
    ),

    "outputs": [

        HIGH_ERROR_PATH.name,

        FORMULA_PATH.name,

        RANGE_PATH.name,

        ELEMENT_PATH.name,

        EXTREME_PATH.name,

        BIAS_PATH.name,

        FULL_PATH.name,

        AUDIT_PATH.name

    ],

    "completed_at": datetime.now().isoformat()

}


with open(
    AUDIT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )


print("\n========== STEP 10 OUTPUT VERIFICATION ==========")

required_outputs = [

    HIGH_ERROR_PATH,

    FORMULA_PATH,

    RANGE_PATH,

    ELEMENT_PATH,

    EXTREME_PATH,

    BIAS_PATH,

    FULL_PATH,

    AUDIT_PATH

]

all_saved = True

for path in required_outputs:

    if path.exists() and path.stat().st_size > 0:

        print("[OK]", path.name)

    else:

        print("[MISSING]", path.name)

        all_saved = False


print("\n" + "=" * 55)

print("STEP 10 - FINAL SUMMARY")

print("=" * 55)

print("Total Samples:", len(df))

print("High Error Materials:", len(high_error))

print("Extreme Band Gap Materials:", len(extreme))

print("Parseable Formulas:", parseable_count)

print("Unparseable Formulas:", unparseable_count)

print(
    "Maximum Prediction Error:",
    round(df["Absolute Error"].max(), 6)
)

if all_saved:

    print("\nSTEP 10 COMPLETED SUCCESSFULLY!")

else:

    print("\nSTEP 10 OUTPUT VERIFICATION FAILED!")

print("=" * 55)