import json
import joblib
import pandas as pd

import numpy as np

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("\n" + "=" * 65)
print("STEP 11 - FAIR MODEL COMPARISON")
print("=" * 65)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

OLD_MODEL_PATH = RESULTS_DIR / "best_extra_trees_model.pkl"

NEW_MODEL_PATH = RESULTS_DIR / "best_bandgap_model_candidate.pkl"

METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("\nChecking Required Files...")

required_files = [
    DATA_PATH,
    OLD_MODEL_PATH,
    NEW_MODEL_PATH,
    METADATA_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file missing: {file_path}"
        )

    print("[OK]", file_path.name)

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

print("\n========== DATA VALIDATION ==========")

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

initial_rows = len(df)

df = df.dropna(
    subset=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
).copy()

print("Removed Invalid Rows:", initial_rows - len(df))

if df.empty:
    raise ValueError("No valid rows available.")

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.dropna(
    axis=1,
    how="all"
)

constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

X = X.drop(
    columns=constant_columns
)

y = df["gap expt"].astype(float)

groups = df["reduced_formula"].astype(str).str.strip()

if groups.eq("").any():
    raise ValueError("Empty composition groups detected.")

if groups.nunique() < 5:
    raise ValueError(
        "At least 5 unique compositions are required."
    )

print("Final Dataset Shape:", df.shape)
print("Feature Count:", X.shape[1])
print("Total Samples:", len(X))
print("Unique Compositions:", groups.nunique())

print("\nLoading Step 4 Metadata...")

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

selected_model = metadata.get(
    "selected_model",
    metadata.get("best_model", "Unknown")
)

print("Step 4 Selected Model:", selected_model)

print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

overlap = set(train_groups).intersection(
    set(test_groups)
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("Training Unique Compositions:", train_groups.nunique())
print("Testing Unique Compositions:", test_groups.nunique())

print("Overlapping Compositions:", len(overlap))

if overlap:
    raise RuntimeError(
        "Composition leakage detected!"
    )

print("Group Separation: PASSED")

print("\nLoading Models...")

old_model = joblib.load(OLD_MODEL_PATH)

new_model = joblib.load(NEW_MODEL_PATH)

models = {
    "Original Extra Trees": old_model,
    "Optimized Candidate": new_model
}

print("\n========== FEATURE COMPATIBILITY ==========")

for model_name, model in models.items():

    expected_features = getattr(
        model,
        "n_features_in_",
        None
    )

    if expected_features is None:

        final_estimator = (
            model.steps[-1][1]
            if hasattr(model, "steps")
            else model
        )

        expected_features = getattr(
            final_estimator,
            "n_features_in_",
            None
        )

    print("\nModel:", model_name)
    print("Dataset Features:", X.shape[1])
    print("Model Expected Features:", expected_features)

    if expected_features is not None:

        if expected_features != X.shape[1]:

            raise ValueError(
                f"Feature mismatch in {model_name}: "
                f"Expected {expected_features}, "
                f"received {X.shape[1]}"
            )

    if hasattr(model, "feature_names_in_"):

        model_features = list(model.feature_names_in_)

        if model_features != list(X.columns):

            raise ValueError(
                f"Feature order mismatch in {model_name}"
            )

    print("Compatibility: PASSED")

print("\n========== OVERALL MODEL COMPARISON ==========")

results = []
predictions = {}

for model_name, model in models.items():

    print("\nEvaluating:", model_name)

    pred = model.predict(X_test)

    if not np.isfinite(pred).all():

        raise ValueError(
            f"Non-finite predictions detected in {model_name}"
        )

    predictions[model_name] = pred

    mae = mean_absolute_error(
        y_test,
        pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            pred
        )
    )

    r2 = r2_score(
        y_test,
        pred
    )

    results.append({

        "Model": model_name,

        "MAE": mae,

        "RMSE": rmse,

        "R2 Score": r2

    })

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)


comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    comparison_df.to_string(index=False)
)

comparison_df.to_csv(
    RESULTS_DIR / "step12_fair_model_comparison.csv",
    index=False
)

print("\n========== BAND GAP GROUP COMPARISON ==========")

bins = [
    -0.001,
    0,
    1,
    3,
    5,
    8,
    np.inf
]

labels = [
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

group_df = pd.DataFrame({

    "Composition": df.iloc[test_idx]["composition"].values,

    "Reduced Formula": groups.iloc[test_idx].values,

    "Actual": y_test.values,

    "Original Prediction": predictions["Original Extra Trees"],

    "Optimized Prediction": predictions["Optimized Candidate"]

})

group_df["Band Gap Group"] = pd.cut(
    group_df["Actual"],
    bins=bins,
    labels=labels
)

group_results = []

for group_name, data in group_df.groupby(
    "Band Gap Group",
    observed=False
):

    if data.empty:
        continue

    for model_name, column in [

        ("Original Extra Trees", "Original Prediction"),

        ("Optimized Candidate", "Optimized Prediction")

    ]:

        actual = data["Actual"]

        predicted = data[column]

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

        group_results.append({

            "Band Gap Group": group_name,

            "Model": model_name,

            "Samples": len(data),

            "MAE": mae,

            "RMSE": rmse,

            "R2 Score": r2

        })


group_results_df = pd.DataFrame(group_results)

print(
    group_results_df.to_string(index=False)
)

group_results_df.to_csv(
    RESULTS_DIR / "step12_group_comparison.csv",
    index=False
)

print("\n========== INDIVIDUAL PREDICTION COMPARISON ==========")

group_df["Original Absolute Error"] = abs(
    group_df["Actual"] -
    group_df["Original Prediction"]
)

group_df["Optimized Absolute Error"] = abs(
    group_df["Actual"] -
    group_df["Optimized Prediction"]
)

group_df["MAE Improvement"] = (
    group_df["Original Absolute Error"] -
    group_df["Optimized Absolute Error"]
)

group_df["Better Model"] = np.select(

    [
        group_df["MAE Improvement"] > 0,

        group_df["MAE Improvement"] < 0
    ],

    [
        "Optimized Candidate",

        "Original Extra Trees"
    ],

    default="Equal"

)

print("Original Better:",
      (group_df["Better Model"] == "Original Extra Trees").sum())

print("Optimized Better:",
      (group_df["Better Model"] == "Optimized Candidate").sum())

print("Equal:",
      (group_df["Better Model"] == "Equal").sum())

group_df.to_csv(
    RESULTS_DIR / "step11_individual_prediction_comparison.csv",
    index=False
)

best_model_name = comparison_df.iloc[0]["Model"]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model_name)

print(
    "Selection Metric: Lowest Group-Aware Test MAE"
)

audit = {

    "step": 11,

    "status": "completed",

    "dataset_samples": int(len(df)),

    "feature_count": int(X.shape[1]),

    "unique_compositions": int(groups.nunique()),

    "training_samples": int(len(X_train)),

    "testing_samples": int(len(X_test)),

    "overlapping_compositions": int(len(overlap)),

    "validation_strategy": "GroupShuffleSplit",

    "random_state": 42,

    "selected_model": str(best_model_name),

    "model_comparison": comparison_df.to_dict(
        orient="records"
    ),

    "feature_compatibility": "passed"

}

with open(
    RESULTS_DIR / "step11_model_comparison_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4,
        default=str
    )

print("\n========== STEP 11 OUTPUT VERIFICATION ==========")

output_files = [

    "step12_fair_model_comparison.csv",

    "step12_group_comparison.csv",

    "step11_individual_prediction_comparison.csv",

    "step11_model_comparison_audit.json"

]

for filename in output_files:

    file_path = RESULTS_DIR / filename

    if file_path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Output file missing: {filename}"
        )

print("\n" + "=" * 60)

print("STEP 11 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Features:", X.shape[1])

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Overlapping Compositions:", len(overlap))

print("\nMODEL COMPARISON:")

print(
    comparison_df.to_string(index=False)
)

print("\nBest Model:", best_model_name)

print("\nSTEP 11 COMPLETED SUCCESSFULLY!")

print("=" * 60)