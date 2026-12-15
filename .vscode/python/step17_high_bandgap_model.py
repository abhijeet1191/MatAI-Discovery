import json
import warnings
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

OLD_MODEL_PATH = RESULTS_DIR / "best_extra_trees_model.pkl"
METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "high_bandgap_model_candidate.pkl"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HIGH_GAP_THRESHOLD = 3.0
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_SPLITS = 5

print("=" * 65)
print("STEP 17 - GROUP-AWARE SPECIALIZED HIGH BAND-GAP MODEL")
print("=" * 65)

print("\nChecking Required Files...")

for path in [DATA_PATH, OLD_MODEL_PATH]:

    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

    print("[OK]", path.name)

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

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

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=["gap expt", "reduced_formula", "composition"]
).copy()

print("Final Dataset Shape:", df.shape)
print("Removed Invalid Rows:", 4604 - len(df))

print("\n========== FEATURE VALIDATION ==========")
feature_columns = None

if METADATA_PATH.exists():

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    feature_columns = metadata.get("feature_columns")

if feature_columns:

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Dataset is missing model features: {missing_features}"
        )

    X = df[feature_columns].copy()

else:

    excluded_columns = [
        "gap expt",
        "composition",
        "reduced_formula"
    ]

    X = df.drop(columns=excluded_columns).copy()

X = X.apply(pd.to_numeric, errors="coerce")

X = X.replace([np.inf, -np.inf], np.nan)

empty_columns = X.columns[X.isna().all()].tolist()

X = X.drop(columns=empty_columns)

constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

X = X.drop(columns=constant_columns)

if X.shape[1] == 0:
    raise ValueError("No usable input features remain.")

y = df["gap expt"].astype(float)

groups = df["reduced_formula"].astype(str)

if not np.isfinite(y).all():
    raise ValueError("Target contains non-finite values.")

print("Total Samples:", len(df))
print("Feature Count:", X.shape[1])
print("Unique Compositions:", groups.nunique())
print("All-Empty Features Removed:", len(empty_columns))
print("Constant Features Removed:", len(constant_columns))

print("\nLoading Step 4 Champion Model...")

original_model = joblib.load(OLD_MODEL_PATH)

expected_features = getattr(
    original_model,
    "n_features_in_",
    None
)

if expected_features is None and hasattr(original_model, "named_steps"):

    final_estimator = original_model.named_steps.get("model")

    if final_estimator is not None:
        expected_features = getattr(
            final_estimator,
            "n_features_in_",
            None
        )

if expected_features is not None:

    if expected_features != X.shape[1]:
        raise ValueError(
            f"Feature mismatch: Model expects {expected_features}, "
            f"but dataset has {X.shape[1]}"
        )

print("Model Loaded Successfully")
print("Model Expected Features:", expected_features)
print("Dataset Features:", X.shape[1])
print("Feature Compatibility: PASSED")

print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

overlap = set(groups_train) & set(groups_test)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Training Unique Groups:", groups_train.nunique())
print("Testing Unique Groups:", groups_test.nunique())
print("Overlapping Compositions:", len(overlap))

if overlap:
    raise ValueError("Group leakage detected!")

print("Group Separation: PASSED")

print("\n========== HIGH BAND-GAP DATA ==========")

train_mask = y_train >= HIGH_GAP_THRESHOLD
test_mask = y_test >= HIGH_GAP_THRESHOLD

X_high_train = X_train.loc[train_mask]
y_high_train = y_train.loc[train_mask]

X_high_test = X_test.loc[test_mask]
y_high_test = y_test.loc[test_mask]

groups_high_train = groups_train.loc[train_mask]
groups_high_test = groups_test.loc[test_mask]

print("Threshold:", HIGH_GAP_THRESHOLD, "eV")
print("High Gap Training Samples:", len(X_high_train))
print("High Gap Testing Samples:", len(X_high_test))
print("High Gap Training Groups:", groups_high_train.nunique())
print("High Gap Testing Groups:", groups_high_test.nunique())

if len(X_high_train) < 30:
    raise ValueError("Insufficient high-gap training samples.")

if len(X_high_test) < 10:
    raise ValueError("Insufficient high-gap testing samples.")

if set(groups_high_train) & set(groups_high_test):
    raise ValueError("High-gap group leakage detected!")

print("\nGenerating Original Model Predictions...")

original_predictions = original_model.predict(X_high_test)

print("\nTraining Specialized High Band-Gap Model...")

specialized_model = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "model",
        ExtraTreesRegressor(
            n_estimators=300,
            max_features=1.0,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

])

specialized_model.fit(
    X_high_train,
    y_high_train
)

print("Specialized Model Training Completed!")

print("\n========== SPECIALIZED MODEL GROUP CV ==========")

cv_results = None

unique_high_groups = groups_high_train.nunique()

if unique_high_groups >= N_SPLITS:

    group_cv = GroupKFold(
        n_splits=N_SPLITS
    )

    cv_results = cross_validate(
        clone(specialized_model),
        X_high_train,
        y_high_train,
        groups=groups_high_train,
        cv=group_cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "MSE": "neg_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1,
        return_train_score=False
    )

    cv_df = pd.DataFrame({

        "Fold": np.arange(1, N_SPLITS + 1),

        "MAE": -cv_results["test_MAE"],

        "RMSE": np.sqrt(-cv_results["test_MSE"]),

        "R2 Score": cv_results["test_R2"]

    })

    print(cv_df.to_string(index=False))

    cv_df.to_csv(
        RESULTS_DIR / "step17_specialized_group_cv.csv",
        index=False
    )

    print("\nMean CV MAE:", cv_df["MAE"].mean())
    print("Mean CV RMSE:", cv_df["RMSE"].mean())
    print("Mean CV R2:", cv_df["R2 Score"].mean())

else:

    print("Insufficient unique groups for GroupKFold.")

print("\nGenerating Specialized Model Predictions...")

specialized_predictions = specialized_model.predict(
    X_high_test
)

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = (
        r2_score(actual, predicted)
        if pd.Series(actual).nunique() > 1
        else np.nan
    )

    print(f"\n{name}")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    return {

        "Model": name,
        "Samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2

    }


print("\n========== HIGH BAND-GAP MODEL COMPARISON ==========")

results = [

    evaluate_model(
        "Original Extra Trees",
        y_high_test,
        original_predictions
    ),

    evaluate_model(
        "Specialized Extra Trees",
        y_high_test,
        specialized_predictions
    )

]

comparison_df = pd.DataFrame(results)

print("\n", comparison_df.to_string(index=False))

print("\n========== RANGE-WISE ERROR ANALYSIS ==========")

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_high_test.index, "composition"
    ].to_numpy(),

    "Reduced Formula": groups_high_test.to_numpy(),

    "Actual Band Gap": y_high_test.to_numpy(),

    "Original Prediction": original_predictions,

    "Specialized Prediction": specialized_predictions

})

prediction_df["Band Gap Group"] = pd.cut(

    prediction_df["Actual Band Gap"],

    bins=[HIGH_GAP_THRESHOLD, 5, 8, np.inf],

    labels=["3-5 eV", "5-8 eV", "Above 8 eV"],

    include_lowest=True

)

prediction_df["Original Absolute Error"] = np.abs(
    prediction_df["Actual Band Gap"] -
    prediction_df["Original Prediction"]
)

prediction_df["Specialized Absolute Error"] = np.abs(
    prediction_df["Actual Band Gap"] -
    prediction_df["Specialized Prediction"]
)

range_results = []

for group, data in prediction_df.groupby(
    "Band Gap Group",
    observed=False
):

    if data.empty:
        continue

    for model_name, column in [

        ("Original Extra Trees", "Original Prediction"),

        ("Specialized Extra Trees", "Specialized Prediction")

    ]:

        actual = data["Actual Band Gap"]
        predicted = data[column]

        range_results.append({

            "Band Gap Group": str(group),

            "Model": model_name,

            "Samples": len(data),

            "MAE": mean_absolute_error(actual, predicted),

            "RMSE": np.sqrt(
                mean_squared_error(actual, predicted)
            ),

            "Maximum Error": np.max(
                np.abs(actual - predicted)
            )

        })

range_df = pd.DataFrame(range_results)

print(range_df.to_string(index=False))

print("\n========== INDIVIDUAL PREDICTION COMPARISON ==========")

original_errors = prediction_df["Original Absolute Error"]

specialized_errors = prediction_df["Specialized Absolute Error"]

original_better = (original_errors < specialized_errors).sum()

specialized_better = (specialized_errors < original_errors).sum()

equal = (original_errors == specialized_errors).sum()

print("Original Model Better:", original_better)
print("Specialized Model Better:", specialized_better)
print("Equal Predictions:", equal)

print("\nSaving Results...")

comparison_df.to_csv(
    RESULTS_DIR / "step17_high_bandgap_comparison.csv",
    index=False
)

range_df.to_csv(
    RESULTS_DIR / "step17_range_wise_results.csv",
    index=False
)

prediction_df.to_csv(
    RESULTS_DIR / "step17_high_bandgap_predictions.csv",
    index=False
)

joblib.dump(
    specialized_model,
    SPECIALIZED_MODEL_PATH
)

specialized_metadata = {

    "model_name": "Specialized Extra Trees",

    "target": "gap expt",

    "high_gap_threshold": HIGH_GAP_THRESHOLD,

    "feature_columns": X.columns.tolist(),

    "feature_count": X.shape[1],

    "training_samples": len(X_high_train),

    "testing_samples": len(X_high_test),

    "training_unique_groups": int(groups_high_train.nunique()),

    "testing_unique_groups": int(groups_high_test.nunique()),

    "group_overlap": len(
        set(groups_high_train) & set(groups_high_test)
    ),

    "random_state": RANDOM_STATE

}

with open(
    RESULTS_DIR / "step17_specialized_model_metadata.json",
    "w"
) as file:

    json.dump(
        specialized_metadata,
        file,
        indent=4
    )

audit = {

    "step": 17,

    "status": "COMPLETED",

    "total_samples": len(df),

    "feature_count": X.shape[1],

    "high_gap_threshold": HIGH_GAP_THRESHOLD,

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "high_gap_training_samples": len(X_high_train),

    "high_gap_testing_samples": len(X_high_test),

    "overlapping_groups": len(overlap),

    "original_model_mae": float(
        comparison_df.iloc[0]["MAE"]
    ),

    "specialized_model_mae": float(
        comparison_df.iloc[1]["MAE"]
    ),

    "original_model_rmse": float(
        comparison_df.iloc[0]["RMSE"]
    ),

    "specialized_model_rmse": float(
        comparison_df.iloc[1]["RMSE"]
    ),

    "original_model_r2": float(
        comparison_df.iloc[0]["R2 Score"]
    ) if pd.notna(comparison_df.iloc[0]["R2 Score"]) else None,

    "specialized_model_r2": float(
        comparison_df.iloc[1]["R2 Score"]
    ) if pd.notna(comparison_df.iloc[1]["R2 Score"]) else None,

    "original_better_samples": int(original_better),

    "specialized_better_samples": int(specialized_better),

    "equal_samples": int(equal)

}

with open(
    RESULTS_DIR / "step17_specialized_model_audit.json",
    "w"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )

print("\n========== STEP 17 OUTPUT VERIFICATION ==========")

output_files = [

    "step17_high_bandgap_comparison.csv",

    "step17_range_wise_results.csv",

    "step17_high_bandgap_predictions.csv",

    "high_bandgap_model_candidate.pkl",

    "step17_specialized_model_metadata.json",

    "step17_specialized_model_audit.json"

]

if cv_results is not None:
    output_files.append("step17_specialized_group_cv.csv")

for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():
        print("[OK]", filename)
    else:
        print("[MISSING]", filename)

print("\n" + "=" * 65)
print("STEP 17 - FINAL SUMMARY")
print("=" * 65)

print("Total Samples:", len(df))
print("Features:", X.shape[1])

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("High Gap Training Samples:", len(X_high_train))
print("High Gap Testing Samples:", len(X_high_test))

print("Overlapping Compositions:", len(overlap))

print("\nMODEL COMPARISON:")
print(comparison_df.to_string(index=False))

print("\nOriginal Model Better:", original_better)
print("Specialized Model Better:", specialized_better)

print("\nSpecialized Model Saved:")
print(SPECIALIZED_MODEL_PATH)

print("\nSTEP 17 COMPLETED SUCCESSFULLY!")
print("=" * 65)