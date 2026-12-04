import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "results" / "oof_predictions.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("Loading OOF predictions...")

df = pd.read_csv(DATA_PATH)

df["Absolute Error"] = abs(
    df["Actual Band Gap"] - df["OOF Predicted Band Gap"]
)

df["Squared Error"] = df["Absolute Error"] ** 2

print("\nDataset Shape:", df.shape)

print("\n========== OVERALL OOF ERROR ANALYSIS ==========")

print("Mean Absolute Error:", df["Absolute Error"].mean())
print("Median Absolute Error:", df["Absolute Error"].median())
print("Maximum Absolute Error:", df["Absolute Error"].max())

print("\n========== ERROR DISTRIBUTION ==========")

thresholds = [0.5, 1.0, 2.0, 3.0]

for threshold in thresholds:

    count = (df["Absolute Error"] > threshold).sum()

    percentage = count / len(df) * 100

    print(
        f"Error > {threshold} eV: "
        f"{count} materials ({percentage:.2f}%)"
    )

print("\n========== GROUP-WISE PERFORMANCE ==========")

groups = {
    "Zero Band Gap": df["Actual Band Gap"] == 0,
    "Non-Zero Band Gap": df["Actual Band Gap"] > 0
}

group_results = []

for group_name, mask in groups.items():

    group_df = df.loc[mask]

    if group_df.empty:
        continue

    actual = group_df["Actual Band Gap"]
    predicted = group_df["OOF Predicted Band Gap"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = (
        r2_score(actual, predicted)
        if actual.nunique() > 1
        else np.nan
    )

    group_results.append({
        "Material Group": group_name,
        "Samples": len(group_df),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "oof_group_performance.csv",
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
            "Actual Band Gap",
            "OOF Predicted Band Gap",
            "Absolute Error"
        ]
    ].to_string(index=False)
)

worst_df.to_csv(
    RESULTS_DIR / "oof_worst_predictions.csv",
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
            "Actual Band Gap",
            "OOF Predicted Band Gap",
            "Absolute Error"
        ]
    ].to_string(index=False)
)

best_df.to_csv(
    RESULTS_DIR / "oof_best_predictions.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "oof_error_analysis.csv",
    index=False
)

print("\nOOF ERROR ANALYSIS COMPLETED!")
print("All results saved in results folder.")