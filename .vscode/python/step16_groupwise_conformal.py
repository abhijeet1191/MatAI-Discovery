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
METADATA_PATH = BASE_DIR / "results" / "best_model_metadata.json"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.10
MIN_GROUP_SAMPLES = 20
RANDOM_STATE = 42

BINS = [-np.inf, 0, 1, 3, 5, 8, np.inf]

LABELS = [
    "0 eV or below",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

print("\n" + "=" * 65)
print("STEP 16 - GROUP-AWARE MONDRIAN CONFORMAL PREDICTION")
print("=" * 65)

for path in [DATA_PATH, MODEL_PATH]:

    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

df = pd.read_csv(DATA_PATH)

print("\nOriginal Dataset Shape:", df.shape)

required_columns = [
    "gap expt",
    "composition",
    "reduced_formula"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df.replace([np.inf, -np.inf], np.nan, inplace=True)

df.dropna(
    subset=["gap expt", "composition", "reduced_formula"],
    inplace=True
)

df.reset_index(drop=True, inplace=True)

print("\n========== DATA VALIDATION ==========")

print("Final Dataset Shape:", df.shape)
print("Total Samples:", len(df))
print("Unique Compositions:", df["reduced_formula"].nunique())

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

X = X.apply(pd.to_numeric, errors="coerce")

X.replace([np.inf, -np.inf], np.nan, inplace=True)

empty_columns = X.columns[X.isna().all()].tolist()

X.drop(
    columns=empty_columns,
    inplace=True
)

y = df["gap expt"]

groups = df["reduced_formula"].astype(str)

feature_columns = X.columns.tolist()

print("\n========== FEATURE VALIDATION ==========")

print("Feature Count:", len(feature_columns))
print("All-Empty Features Removed:", len(empty_columns))

if X.shape[1] == 0:
    raise ValueError("No usable input features found.")

print("\nLoading Step 4 Champion Model...")

saved_model = joblib.load(MODEL_PATH)

if METADATA_PATH.exists():

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    expected_features = metadata.get("feature_columns")

    if expected_features is not None:

        if feature_columns != expected_features:

            raise ValueError(
                "Feature names/order do not match Step 4 metadata."
            )

print("Model Loaded Successfully")

expected_count = getattr(
    saved_model,
    "n_features_in_",
    len(feature_columns)
)

if expected_count != len(feature_columns):

    raise ValueError(
        f"Feature mismatch: Dataset={len(feature_columns)}, "
        f"Model={expected_count}"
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

X_train = X.iloc[train_idx]
X_temp = X.iloc[temp_idx]

y_train = y.iloc[train_idx]
y_temp = y.iloc[temp_idx]

groups_train = groups.iloc[train_idx]
groups_temp = groups.iloc[temp_idx]


split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=RANDOM_STATE
)

cal_local_idx, test_local_idx = next(
    split_2.split(
        X_temp,
        y_temp,
        groups_temp
    )
)

X_cal = X_temp.iloc[cal_local_idx]
X_test = X_temp.iloc[test_local_idx]

y_cal = y_temp.iloc[cal_local_idx]
y_test = y_temp.iloc[test_local_idx]

groups_cal = groups_temp.iloc[cal_local_idx]
groups_test = groups_temp.iloc[test_local_idx]


train_groups = set(groups_train)
cal_groups_set = set(groups_cal)
test_groups_set = set(groups_test)

overlap = (
    (train_groups & cal_groups_set)
    | (train_groups & test_groups_set)
    | (cal_groups_set & test_groups_set)
)

print("Training Samples:", len(X_train))
print("Calibration Samples:", len(X_cal))
print("Testing Samples:", len(X_test))

print("Training Groups:", len(train_groups))
print("Calibration Groups:", len(cal_groups_set))
print("Testing Groups:", len(test_groups_set))

print("Overlapping Groups:", len(overlap))

if overlap:
    raise ValueError("Group leakage detected!")

print("Group Separation: PASSED")

print("\nTraining Extra Trees Model...")

model = clone(saved_model)

model.fit(X_train, y_train)

print("Model Training Completed!")

def conformal_quantile(errors, alpha=0.10):

    errors = np.asarray(errors, dtype=float)

    errors = errors[np.isfinite(errors)]

    n = len(errors)

    if n == 0:
        return np.inf

    rank = int(np.ceil((n + 1) * (1 - alpha)))

    if rank > n:
        return np.inf

    return float(
        np.sort(errors)[rank - 1]
    )

print("\nGenerating Calibration Predictions...")

cal_pred = model.predict(X_cal)

if not np.isfinite(cal_pred).all():
    raise ValueError("Non-finite calibration predictions detected.")

cal_errors = np.abs(
    y_cal.to_numpy() - cal_pred
)

cal_pred_groups = pd.cut(
    cal_pred,
    bins=BINS,
    labels=LABELS,
    include_lowest=True
)

global_q = conformal_quantile(
    cal_errors,
    ALPHA
)

print("Global Calibration Quantile:", global_q)

print("\n========== GROUP-WISE CALIBRATION ==========")

group_quantiles = {}
calibration_results = []

for group_name in LABELS:

    mask = (
        np.asarray(cal_pred_groups == group_name)
    )

    group_errors = cal_errors[mask]

    n = len(group_errors)

    if n < MIN_GROUP_SAMPLES:

        q = global_q
        method = "Global fallback"

    else:

        q = conformal_quantile(
            group_errors,
            ALPHA
        )

        if not np.isfinite(q):

            q = global_q
            method = "Global fallback"

        else:

            method = "Group calibration"

    group_quantiles[group_name] = q

    calibration_results.append({

        "Predicted Band Gap Group": group_name,
        "Calibration Samples": n,
        "Calibration Quantile": q,
        "Method": method

    })

    print(
        f"{group_name}: "
        f"Samples={n}, "
        f"Quantile={q:.5f}, "
        f"Method={method}"
    )

print("\nGenerating Test Predictions...")

test_pred = model.predict(X_test)

if not np.isfinite(test_pred).all():
    raise ValueError("Non-finite test predictions detected.")

test_pred_groups = pd.cut(
    test_pred,
    bins=BINS,
    labels=LABELS,
    include_lowest=True
)

test_quantiles = np.array([

    group_quantiles[str(group)]

    for group in test_pred_groups

])

lower = test_pred - test_quantiles
upper = test_pred + test_quantiles

actual = y_test.to_numpy()

covered = (
    (actual >= lower) &
    (actual <= upper)
)

interval_width = upper - lower

coverage = covered.mean() * 100

mae = mean_absolute_error(
    actual,
    test_pred
)

rmse = np.sqrt(
    mean_squared_error(actual, test_pred)
)

r2 = r2_score(actual, test_pred)

print("\n========== OVERALL RELIABILITY ==========")

print("Target Coverage:", (1 - ALPHA) * 100, "%")
print("Actual Coverage:", coverage, "%")
print("Average Interval Width:", interval_width.mean())
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

prediction_df = pd.DataFrame({

    "Composition": df.loc[X_test.index, "composition"].to_numpy(),

    "Reduced Formula": groups_test.to_numpy(),

    "Actual Band Gap": actual,

    "Predicted Band Gap": test_pred,

    "Predicted Group": [
        str(group) for group in test_pred_groups
    ],

    "Lower Bound": lower,

    "Upper Bound": upper,

    "Interval Width": interval_width,

    "Absolute Error": np.abs(actual - test_pred),

    "Covered": covered

})

prediction_df.to_csv(
    RESULTS_DIR / "step16_groupwise_predictions.csv",
    index=False
)

print("\n========== PREDICTED GROUP RELIABILITY ==========")

group_results = []

for group_name, data in prediction_df.groupby(
    "Predicted Group",
    observed=False
):

    if data.empty:
        continue

    group_results.append({

        "Predicted Group": group_name,

        "Samples": len(data),

        "Coverage Percentage": (
            data["Covered"].mean() * 100
        ),

        "Average Interval Width": (
            data["Interval Width"].mean()
        ),

        "MAE": data["Absolute Error"].mean()

    })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "step16_groupwise_reliability.csv",
    index=False
)

calibration_df = pd.DataFrame(calibration_results)

calibration_df.to_csv(
    RESULTS_DIR / "step16_calibration_quantiles.csv",
    index=False
)

summary = pd.DataFrame([{

    "Target Coverage": (1 - ALPHA) * 100,

    "Actual Coverage": coverage,

    "Average Interval Width": interval_width.mean(),

    "Global Calibration Quantile": global_q,

    "MAE": mae,

    "RMSE": rmse,

    "R2": r2,

    "Training Samples": len(X_train),

    "Calibration Samples": len(X_cal),

    "Test Samples": len(X_test),

    "Overlapping Groups": len(overlap)

}])

summary.to_csv(
    RESULTS_DIR / "step16_summary.csv",
    index=False
)

audit = {

    "step": 16,

    "method": "Group-Aware Mondrian Conformal Prediction",

    "alpha": ALPHA,

    "target_coverage": (1 - ALPHA) * 100,

    "actual_coverage": float(coverage),

    "average_interval_width": float(
        interval_width.mean()
    ),

    "global_quantile": float(global_q),

    "training_samples": len(X_train),

    "calibration_samples": len(X_cal),

    "test_samples": len(X_test),

    "training_groups": len(train_groups),

    "calibration_groups": len(cal_groups_set),

    "test_groups": len(test_groups_set),

    "overlapping_groups": len(overlap),

    "group_separation": "PASSED",

    "mae": float(mae),

    "rmse": float(rmse),

    "r2": float(r2)

}

with open(
    RESULTS_DIR / "step16_conformal_audit.json",
    "w"
) as file:

    json.dump(audit, file, indent=4)

print("\n========== STEP 16 OUTPUT VERIFICATION ==========")

output_files = [

    "step16_groupwise_predictions.csv",

    "step16_groupwise_reliability.csv",

    "step16_calibration_quantiles.csv",

    "step16_summary.csv",

    "step16_conformal_audit.json"

]

for filename in output_files:

    path = RESULTS_DIR / filename

    status = "[OK]" if path.exists() else "[MISSING]"

    print(status, filename)


print("\n" + "=" * 65)
print("STEP 16 - FINAL SUMMARY")
print("=" * 65)

print("Total Samples:", len(df))
print("Training Samples:", len(X_train))
print("Calibration Samples:", len(X_cal))
print("Test Samples:", len(X_test))

print("Target Coverage:", (1 - ALPHA) * 100, "%")
print("Actual Coverage:", round(coverage, 2), "%")

print(
    "Average Interval Width:",
    round(interval_width.mean(), 4)
)

print("MAE:", round(mae, 6))
print("RMSE:", round(rmse, 6))
print("R2 Score:", round(r2, 6))

print("Overlapping Groups:", len(overlap))

print("\nSTEP 16 COMPLETED SUCCESSFULLY!")