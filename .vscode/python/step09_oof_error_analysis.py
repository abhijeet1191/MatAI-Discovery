import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "results" / "oof_predictions.csv"

RESULTS_DIR = BASE_DIR / "results"

ERROR_DIR = RESULTS_DIR / "oof_error_analysis"

ERROR_DIR.mkdir(parents=True, exist_ok=True)

FULL_ERROR_PATH = RESULTS_DIR / "oof_error_analysis.csv"

GROUP_PATH = RESULTS_DIR / "oof_group_performance.csv"

RANGE_PATH = RESULTS_DIR / "oof_bandgap_range_performance.csv"

FOLD_PATH = RESULTS_DIR / "oof_fold_performance.csv"

DISTRIBUTION_PATH = RESULTS_DIR / "oof_error_distribution.csv"

WORST_PATH = RESULTS_DIR / "oof_worst_predictions.csv"

BEST_PATH = RESULTS_DIR / "oof_best_predictions.csv"

AUDIT_PATH = RESULTS_DIR / "step9_oof_error_audit.json"


print("\n" + "=" * 55)

print("STEP 9 - OOF ERROR ANALYSIS")

print("=" * 55)


print("\nLoading OOF Predictions...")

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"OOF predictions not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)


print("\n========== DATA VALIDATION ==========")

required_columns = [
    "Composition",
    "Reduced Formula",
    "Actual Band Gap",
    "OOF Predicted Band Gap",
    "Fold"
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

df["Fold"] = pd.to_numeric(
    df["Fold"],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_mask = (
    df["Actual Band Gap"].notna()
    & df["OOF Predicted Band Gap"].notna()
    & df["Fold"].notna()
    & df["Composition"].notna()
    & df["Reduced Formula"].notna()
)

removed_rows = int((~valid_mask).sum())

df = df.loc[valid_mask].copy()

df.reset_index(drop=True, inplace=True)

if df.empty:

    raise ValueError(
        "No valid OOF prediction records available."
    )

print("Removed Invalid Rows:", removed_rows)

print("Final Dataset Shape:", df.shape)

print("Total Valid Predictions:", len(df))


print("\n========== CALCULATING ERRORS ==========")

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

df["Percentage Error"] = np.where(
    df["Actual Band Gap"] != 0,
    (
        df["Absolute Error"]
        / np.abs(df["Actual Band Gap"])
    ) * 100,
    np.nan
)

df["Prediction Status"] = np.where(
    df["Error"] > 0,
    "Underprediction",
    np.where(
        df["Error"] < 0,
        "Overprediction",
        "Exact Prediction"
    )
)

print("Error Calculation Completed.")


print("\n========== OVERALL OOF ERROR ANALYSIS ==========")

actual = df["Actual Band Gap"]

predicted = df["OOF Predicted Band Gap"]

mae = mean_absolute_error(
    actual,
    predicted
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)

r2 = (
    r2_score(actual, predicted)
    if actual.nunique() > 1
    else np.nan
)

median_error = df["Absolute Error"].median()

maximum_error = df["Absolute Error"].max()

mean_error = df["Error"].mean()

print("MAE:", mae)

print("RMSE:", rmse)

print("R2 Score:", r2)

print("Mean Absolute Error:", df["Absolute Error"].mean())

print("Median Absolute Error:", median_error)

print("Maximum Absolute Error:", maximum_error)

print("Mean Signed Error:", mean_error)


print("\n========== ERROR DISTRIBUTION ==========")

thresholds = [
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0
]

distribution_results = []

for threshold in thresholds:

    count = int(
        (df["Absolute Error"] > threshold).sum()
    )

    percentage = (
        count / len(df)
    ) * 100

    distribution_results.append({

        "Error Threshold (eV)": threshold,

        "Samples Above Threshold": count,

        "Percentage (%)": percentage

    })

    print(
        f"Error > {threshold} eV: "
        f"{count} materials ({percentage:.2f}%)"
    )

distribution_df = pd.DataFrame(
    distribution_results
)

distribution_df.to_csv(
    DISTRIBUTION_PATH,
    index=False
)


print("\n========== PREDICTION DIRECTION ==========")

direction_results = []

for status, group_df in df.groupby(
    "Prediction Status"
):

    direction_results.append({

        "Prediction Status": status,

        "Samples": len(group_df),

        "Percentage (%)": (
            len(group_df) / len(df)
        ) * 100,

        "Mean Absolute Error": group_df[
            "Absolute Error"
        ].mean()

    })

direction_df = pd.DataFrame(
    direction_results
)

print(
    direction_df.to_string(index=False)
)


print("\n========== GROUP-WISE PERFORMANCE ==========")

groups = {

    "Negative Band Gap": (
        df["Actual Band Gap"] < 0
    ),

    "Zero Band Gap": (
        df["Actual Band Gap"] == 0
    ),

    "Non-Zero Positive Band Gap": (
        df["Actual Band Gap"] > 0
    )

}

group_results = []

for group_name, mask in groups.items():

    group_df = df.loc[mask]

    if group_df.empty:

        continue

    group_actual = group_df["Actual Band Gap"]

    group_predicted = group_df[
        "OOF Predicted Band Gap"
    ]

    group_mae = mean_absolute_error(
        group_actual,
        group_predicted
    )

    group_rmse = np.sqrt(
        mean_squared_error(
            group_actual,
            group_predicted
        )
    )

    group_r2 = (
        r2_score(
            group_actual,
            group_predicted
        )
        if group_actual.nunique() > 1
        else np.nan
    )

    group_results.append({

        "Material Group": group_name,

        "Samples": len(group_df),

        "MAE": group_mae,

        "RMSE": group_rmse,

        "R2 Score": group_r2

    })

group_results_df = pd.DataFrame(
    group_results
)

print(
    group_results_df.to_string(index=False)
)

group_results_df.to_csv(
    GROUP_PATH,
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

df["Band Gap Range"] = pd.cut(
    df["Actual Band Gap"],
    bins=bins,
    labels=labels,
    right=False
)

range_results = []

for range_name, range_df in df.groupby(
    "Band Gap Range",
    observed=False
):

    if range_df.empty:

        continue

    range_actual = range_df["Actual Band Gap"]

    range_predicted = range_df[
        "OOF Predicted Band Gap"
    ]

    range_mae = mean_absolute_error(
        range_actual,
        range_predicted
    )

    range_rmse = np.sqrt(
        mean_squared_error(
            range_actual,
            range_predicted
        )
    )

    range_r2 = (
        r2_score(
            range_actual,
            range_predicted
        )
        if range_actual.nunique() > 1
        else np.nan
    )

    range_results.append({

        "Band Gap Range": str(range_name),

        "Samples": len(range_df),

        "MAE": range_mae,

        "RMSE": range_rmse,

        "R2 Score": range_r2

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


print("\n========== FOLD-WISE PERFORMANCE ==========")

fold_results = []

for fold_number, fold_df in df.groupby("Fold"):

    fold_actual = fold_df["Actual Band Gap"]

    fold_predicted = fold_df[
        "OOF Predicted Band Gap"
    ]

    fold_results.append({

        "Fold": int(fold_number),

        "Samples": len(fold_df),

        "MAE": mean_absolute_error(
            fold_actual,
            fold_predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                fold_actual,
                fold_predicted
            )
        ),

        "R2 Score": (
            r2_score(
                fold_actual,
                fold_predicted
            )
            if fold_actual.nunique() > 1
            else np.nan
        )

    })

fold_results_df = pd.DataFrame(
    fold_results
)

print(
    fold_results_df.to_string(index=False)
)

fold_results_df.to_csv(
    FOLD_PATH,
    index=False
)


print("\n========== TOP 20 WORST PREDICTIONS ==========")

worst_df = df.sort_values(
    by="Absolute Error",
    ascending=False
).head(20)

print(
    worst_df[
        [
            "Composition",
            "Reduced Formula",
            "Actual Band Gap",
            "OOF Predicted Band Gap",
            "Absolute Error",
            "Prediction Status",
            "Fold"
        ]
    ].to_string(index=False)
)

worst_df.to_csv(
    WORST_PATH,
    index=False
)


print("\n========== TOP 20 BEST PREDICTIONS ==========")

best_df = df.sort_values(
    by="Absolute Error",
    ascending=True
).head(20)

print(
    best_df[
        [
            "Composition",
            "Reduced Formula",
            "Actual Band Gap",
            "OOF Predicted Band Gap",
            "Absolute Error",
            "Prediction Status",
            "Fold"
        ]
    ].to_string(index=False)
)

best_df.to_csv(
    BEST_PATH,
    index=False
)


df.to_csv(
    FULL_ERROR_PATH,
    index=False
)

print("\nComplete Error Analysis Saved.")


print("\nGenerating Error Distribution Plot...")

plt.figure(figsize=(10, 6))

plt.hist(
    df["Absolute Error"],
    bins=40,
    edgecolor="black"
)

plt.xlabel("Absolute Prediction Error (eV)")

plt.ylabel("Number of Materials")

plt.title("OOF Prediction Error Distribution")

plt.tight_layout()

plt.savefig(
    ERROR_DIR / "oof_error_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nGenerating Actual vs Predicted Plot...")

plt.figure(figsize=(8, 8))

plt.scatter(
    df["Actual Band Gap"],
    df["OOF Predicted Band Gap"],
    alpha=0.5
)

plot_min = min(
    df["Actual Band Gap"].min(),
    df["OOF Predicted Band Gap"].min()
)

plot_max = max(
    df["Actual Band Gap"].max(),
    df["OOF Predicted Band Gap"].max()
)

plt.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    linestyle="--"
)

plt.xlabel("Actual Band Gap (eV)")

plt.ylabel("OOF Predicted Band Gap (eV)")

plt.title("OOF Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    ERROR_DIR / "oof_actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nGenerating Residual Plot...")

plt.figure(figsize=(10, 6))

plt.scatter(
    df["OOF Predicted Band Gap"],
    df["Error"],
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("OOF Predicted Band Gap (eV)")

plt.ylabel("Residual (Actual - Predicted)")

plt.title("OOF Residual Analysis")

plt.tight_layout()

plt.savefig(
    ERROR_DIR / "oof_residual_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


audit = {

    "step": "Step 9 - OOF Error Analysis",

    "status": "SUCCESS",

    "total_samples": len(df),

    "removed_invalid_rows": removed_rows,

    "overall_mae": float(mae),

    "overall_rmse": float(rmse),

    "overall_r2": (
        float(r2)
        if np.isfinite(r2)
        else None
    ),

    "mean_absolute_error": float(
        df["Absolute Error"].mean()
    ),

    "median_absolute_error": float(
        median_error
    ),

    "maximum_absolute_error": float(
        maximum_error
    ),

    "mean_signed_error": float(
        mean_error
    ),

    "underpredictions": int(
        (df["Prediction Status"] == "Underprediction").sum()
    ),

    "overpredictions": int(
        (df["Prediction Status"] == "Overprediction").sum()
    ),

    "exact_predictions": int(
        (df["Prediction Status"] == "Exact Prediction").sum()
    ),

    "outputs": [

        FULL_ERROR_PATH.name,

        GROUP_PATH.name,

        RANGE_PATH.name,

        FOLD_PATH.name,

        DISTRIBUTION_PATH.name,

        WORST_PATH.name,

        BEST_PATH.name,

        "oof_error_distribution.png",

        "oof_actual_vs_predicted.png",

        "oof_residual_plot.png",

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


print("\n========== STEP 9 OUTPUT VERIFICATION ==========")

required_outputs = [

    FULL_ERROR_PATH,

    GROUP_PATH,

    RANGE_PATH,

    FOLD_PATH,

    DISTRIBUTION_PATH,

    WORST_PATH,

    BEST_PATH,

    ERROR_DIR / "oof_error_distribution.png",

    ERROR_DIR / "oof_actual_vs_predicted.png",

    ERROR_DIR / "oof_residual_plot.png",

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

print("STEP 9 - FINAL SUMMARY")

print("=" * 55)

print("Total Samples:", len(df))

print("MAE:", round(mae, 6))

print("RMSE:", round(rmse, 6))

print(
    "R2 Score:",
    round(r2, 6) if np.isfinite(r2) else "N/A"
)

print("Worst Prediction Error:", round(maximum_error, 6))

print(
    "Underpredictions:",
    (df["Prediction Status"] == "Underprediction").sum()
)

print(
    "Overpredictions:",
    (df["Prediction Status"] == "Overprediction").sum()
)

if all_saved:

    print("\nSTEP 9 COMPLETED SUCCESSFULLY!")

else:

    print("\nSTEP 9 OUTPUT VERIFICATION FAILED!")

print("=" * 55)