import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.10
RANDOM_STATE = 42


print("=" * 65)
print("STEP 15 - GROUP-AWARE CONFORMAL PREDICTION")
print("=" * 65)

print("\nChecking Required Files...")

for path in [DATA_PATH, MODEL_PATH]:

    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

    print("[OK]", path.name)

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "gap expt",
    "composition",
    "reduced_formula"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

original_shape = df.shape

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=["gap expt", "composition", "reduced_formula"]
).copy()

df["reduced_formula"] = (
    df["reduced_formula"].astype(str).str.strip()
)

df = df[df["reduced_formula"] != ""]

df = df.reset_index(drop=True)

print("Original Dataset Shape:", original_shape)
print("Final Dataset Shape:", df.shape)
print("Removed Invalid Rows:", original_shape[0] - len(df))

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

y = df["gap expt"]

groups = df["reduced_formula"]

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

empty_columns = X.columns[X.isna().all()].tolist()

if empty_columns:
    X = X.drop(columns=empty_columns)

if X.shape[1] == 0:
    raise ValueError("No valid input features available.")

print("\n========== FEATURE VALIDATION ==========")

print("Total Samples:", len(X))
print("Feature Count:", X.shape[1])
print("Unique Compositions:", groups.nunique())
print("All-Empty Features Removed:", len(empty_columns))

print("\nLoading Step 4 Champion Model...")

saved_model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully")

if hasattr(saved_model, "feature_names_in_"):

    expected_features = list(saved_model.feature_names_in_)

    if expected_features != list(X.columns):

        raise ValueError(
            "Feature names or order do not match Step 4 model."
        )

if hasattr(saved_model, "n_features_in_"):

    if saved_model.n_features_in_ != X.shape[1]:

        raise ValueError(
            "Feature count does not match the trained model."
        )

print("Feature Compatibility: PASSED")


print("\n========== GROUP-AWARE DATA SPLIT ==========")

split_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.40,
    random_state=RANDOM_STATE
)

train_idx, temp_idx = next(
    split_1.split(X, y, groups)
)

X_temp = X.iloc[temp_idx]
y_temp = y.iloc[temp_idx]
groups_temp = groups.iloc[temp_idx]

split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=RANDOM_STATE
)

cal_relative_idx, test_relative_idx = next(
    split_2.split(X_temp, y_temp, groups_temp)
)

cal_idx = temp_idx[cal_relative_idx]
test_idx = temp_idx[test_relative_idx]


X_train = X.iloc[train_idx]
X_cal = X.iloc[cal_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_cal = y.iloc[cal_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]
groups_cal = groups.iloc[cal_idx]
groups_test = groups.iloc[test_idx]

train_groups = set(groups_train)
cal_groups = set(groups_cal)
test_groups = set(groups_test)

overlap_train_cal = len(train_groups & cal_groups)
overlap_train_test = len(train_groups & test_groups)
overlap_cal_test = len(cal_groups & test_groups)

total_overlap = (
    overlap_train_cal +
    overlap_train_test +
    overlap_cal_test
)

if total_overlap != 0:
    raise ValueError("Group leakage detected!")

print("Training Samples:", len(X_train))
print("Calibration Samples:", len(X_cal))
print("Test Samples:", len(X_test))

print("Training Groups:", len(train_groups))
print("Calibration Groups:", len(cal_groups))
print("Test Groups:", len(test_groups))

print("Total Overlapping Groups:", total_overlap)
print("Group Separation: PASSED")

print("\nTraining Extra Trees Model...")

model = clone(saved_model)

model.fit(X_train, y_train)

print("Model Training Completed!")

print("\nCalculating Calibration Residuals...")

cal_predictions = model.predict(X_cal)

cal_errors = np.abs(
    y_cal.to_numpy() - cal_predictions
)

n_cal = len(cal_errors)

if n_cal == 0:
    raise ValueError("Calibration dataset is empty.")


rank = int(
    np.ceil((n_cal + 1) * (1 - ALPHA))
)

if rank > n_cal:

    q_hat = np.inf

else:

    q_hat = np.sort(cal_errors)[rank - 1]


print("Calibration Samples:", n_cal)
print("Alpha:", ALPHA)
print("Target Coverage:", (1 - ALPHA) * 100, "%")
print("Quantile Rank:", rank)
print("Calibration Quantile:", q_hat)


print("\nGenerating Test Predictions...")

test_predictions = model.predict(X_test)

actual = y_test.to_numpy()

lower_bound = test_predictions - q_hat
upper_bound = test_predictions + q_hat

covered = (
    (actual >= lower_bound) &
    (actual <= upper_bound)
)

interval_width = upper_bound - lower_bound

coverage = covered.mean()

print("\n========== OVERALL RELIABILITY ==========")

print("Target Coverage:", (1 - ALPHA) * 100, "%")
print("Actual Test Coverage:", coverage * 100, "%")
print("Average Interval Width:", interval_width.mean())
print("Calibration Quantile:", q_hat)

mae = mean_absolute_error(
    actual,
    test_predictions
)

rmse = np.sqrt(
    mean_squared_error(actual, test_predictions)
)

r2 = r2_score(
    actual,
    test_predictions
) if len(np.unique(actual)) > 1 else np.nan


print("\n========== TEST MODEL PERFORMANCE ==========")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


prediction_df = pd.DataFrame({

    "Composition": df.loc[test_idx, "composition"].to_numpy(),

    "Reduced Formula": groups_test.to_numpy(),

    "Actual Band Gap": actual,

    "Predicted Band Gap": test_predictions,

    "Lower Bound 90%": lower_bound,

    "Upper Bound 90%": upper_bound,

    "Absolute Error": np.abs(
        actual - test_predictions
    ),

    "Interval Width": interval_width,

    "Covered": covered

})

prediction_df.to_csv(
    RESULTS_DIR / "prediction_reliability_results.csv",
    index=False
)

print("\nPrediction Results Saved!")


print("\n========== GROUP-WISE RELIABILITY ==========")

bins = [-0.001, 0, 1, 3, 5, 8, np.inf]

labels = [
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

prediction_df["Band Gap Group"] = pd.cut(
    prediction_df["Actual Band Gap"],
    bins=bins,
    labels=labels
)

group_results = []

for group_name, group in prediction_df.groupby(
    "Band Gap Group",
    observed=False
):

    if group.empty:
        continue

    group_results.append({

        "Band Gap Group": str(group_name),

        "Samples": len(group),

        "Coverage Percentage": (
            group["Covered"].mean() * 100
        ),

        "Average Interval Width": (
            group["Interval Width"].mean()
        ),

        "MAE": group["Absolute Error"].mean()

    })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "group_wise_prediction_reliability.csv",
    index=False
)


summary = pd.DataFrame([{

    "Target Coverage": (1 - ALPHA) * 100,

    "Actual Test Coverage": coverage * 100,

    "Calibration Quantile": q_hat,

    "Average Interval Width": interval_width.mean(),

    "Test MAE": mae,

    "Test RMSE": rmse,

    "Test R2": r2,

    "Training Samples": len(X_train),

    "Calibration Samples": len(X_cal),

    "Test Samples": len(X_test),

    "Training Groups": len(train_groups),

    "Calibration Groups": len(cal_groups),

    "Test Groups": len(test_groups),

    "Overlapping Groups": total_overlap

}])

summary.to_csv(
    RESULTS_DIR / "prediction_reliability_summary.csv",
    index=False
)


audit = {

    "Step": 15,

    "Method": "Group-Aware Split Conformal Prediction",

    "Model": "ExtraTreesRegressor",

    "Alpha": ALPHA,

    "Target Coverage": (1 - ALPHA) * 100,

    "Actual Test Coverage": float(coverage * 100),

    "Calibration Quantile": (
        float(q_hat) if np.isfinite(q_hat) else "Infinity"
    ),

    "Training Samples": len(X_train),

    "Calibration Samples": len(X_cal),

    "Test Samples": len(X_test),

    "Training Groups": len(train_groups),

    "Calibration Groups": len(cal_groups),

    "Test Groups": len(test_groups),

    "Overlapping Groups": total_overlap,

    "MAE": float(mae),

    "RMSE": float(rmse),

    "R2 Score": float(r2) if np.isfinite(r2) else None

}

with open(
    RESULTS_DIR / "step15_conformal_audit.json",
    "w"
) as file:

    json.dump(audit, file, indent=4)


print("\n========== STEP 15 OUTPUT VERIFICATION ==========")

output_files = [

    "prediction_reliability_results.csv",

    "group_wise_prediction_reliability.csv",

    "prediction_reliability_summary.csv",

    "step15_conformal_audit.json"

]

for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        print("[MISSING]", filename)


print("\n" + "=" * 65)

print("STEP 15 - FINAL SUMMARY")

print("=" * 65)

print("Total Samples:", len(df))

print("Training Samples:", len(X_train))

print("Calibration Samples:", len(X_cal))

print("Test Samples:", len(X_test))

print("Target Coverage:", (1 - ALPHA) * 100, "%")

print("Actual Test Coverage:", round(coverage * 100, 2), "%")

print("Average Interval Width:", round(interval_width.mean(), 4))

print("MAE:", round(mae, 6))

print("RMSE:", round(rmse, 6))

print("R2 Score:", round(r2, 6))

print("Overlapping Groups:", total_overlap)

print("\nSTEP 15 COMPLETED SUCCESSFULLY!")

print("=" * 65)