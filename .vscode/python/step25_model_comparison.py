import joblib
import numpy as np
import pandas as pd
import json

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# STEP 25 - MODEL COMPARISON
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


MODEL_PATHS = {

    "Original Extra Trees":
        RESULTS_DIR / "best_extra_trees_model.pkl",

    "Step 20 General Model":
        RESULTS_DIR / "step20_general_model_candidate.pkl"

}


COMPARISON_PATH = (
    RESULTS_DIR / "step25_model_comparison.csv"
)

PREDICTION_PATH = (
    RESULTS_DIR / "step25_prediction_comparison.csv"
)

REPORT_PATH = (
    RESULTS_DIR / "step25_model_comparison_audit.json"
)

RANDOM_STATE = 42


print("=" * 60)
print("STEP 25 - MODEL COMPARISON")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\n========== FILE VALIDATION ==========")

if not DATA_PATH.exists():

    raise FileNotFoundError(DATA_PATH)


for name, path in MODEL_PATHS.items():

    if not path.exists():

        raise FileNotFoundError(
            f"{name} not found: {path}"
        )

    print(f"[OK] {name}: {path.name}")


# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "composition",
    "reduced_formula",
    "gap expt"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.dropna(
    subset=["gap expt", "composition"]
).copy()

df = df.reset_index(drop=True)


X = df.drop(
    columns=[
        "composition",
        "reduced_formula",
        "gap expt"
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

y = df["gap expt"]

groups = df["composition"].astype(str)


print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Compositions:", groups.nunique())


# =====================================================
# 3. GROUP-AWARE TEST SPLIT
# =====================================================

print("\n========== GROUP-AWARE TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

development_idx, test_idx = next(
    splitter.split(
        X,
        y,
        groups
    )
)


X_test = X.iloc[test_idx].copy()

y_test = y.iloc[test_idx].copy()

test_groups = groups.iloc[test_idx]


print("Development Samples:", len(development_idx))
print("Test Samples:", len(X_test))
print("Test Unique Groups:", test_groups.nunique())


if len(set(test_groups)) != len(test_groups):

    raise ValueError(
        "Duplicate composition groups found in test set."
    )


print("Group Separation: PASSED")


# =====================================================
# 4. LOAD MODELS
# =====================================================

print("\n========== MODEL INSPECTION ==========")

models = {}

predictions = {}

comparison_rows = []


for name, path in MODEL_PATHS.items():

    print(f"\nInspecting: {name}")

    model = joblib.load(path)

    models[name] = model

    print("Model Type:", type(model).__name__)

    expected_features = getattr(
        model,
        "n_features_in_",
        None
    )

    print("Expected Features:", expected_features)

    print("Dataset Features:", X.shape[1])


    # Feature count validation

    if expected_features is not None:

        if expected_features != X.shape[1]:

            raise ValueError(
                f"{name}: Feature count mismatch."
            )


    # Feature name and order validation

    feature_names = getattr(
        model,
        "feature_names_in_",
        None
    )

    if feature_names is not None:

        feature_match = (
            list(feature_names) == list(X.columns)
        )

        print(
            "Feature Names Match:",
            feature_match
        )

        if not feature_match:

            raise ValueError(
                f"{name}: Feature names/order mismatch."
            )

    else:

        feature_match = None

        print(
            "Feature Names Metadata: Not Available"
        )


    # Prediction consistency

    sample = X_test.iloc[:20]

    prediction_1 = model.predict(sample)

    prediction_2 = model.predict(sample)

    consistent = np.allclose(
        prediction_1,
        prediction_2
    )

    print(
        "Prediction Consistency:",
        consistent
    )

    if not consistent:

        raise ValueError(
            f"{name}: Prediction consistency failed."
        )


    # Complete test predictions

    pred = np.asarray(
        model.predict(X_test)
    ).ravel()

    predictions[name] = pred

    print("Prediction Successful: YES")

    print("First 5 Predictions:", pred[:5])


# =====================================================
# 5. MODEL PERFORMANCE EVALUATION
# =====================================================

print("\n========== MODEL PERFORMANCE COMPARISON ==========")


for name, pred in predictions.items():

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

    comparison_rows.append({

        "Model": name,

        "Model File": MODEL_PATHS[name].name,

        "Samples": len(y_test),

        "MAE": mae,

        "RMSE": rmse,

        "R2 Score": r2

    })


comparison_df = pd.DataFrame(
    comparison_rows
)


print(
    comparison_df.to_string(index=False)
)


# =====================================================
# 6. PREDICTION DIFFERENCE ANALYSIS
# =====================================================

print("\n========== PREDICTION DIFFERENCE ANALYSIS ==========")


model_names = list(predictions.keys())

pred_a = predictions[model_names[0]]

pred_b = predictions[model_names[1]]


difference = np.abs(
    pred_a - pred_b
)


mean_difference = np.mean(
    difference
)

maximum_difference = np.max(
    difference
)

identical = np.allclose(
    pred_a,
    pred_b
)


print(
    "Mean Absolute Prediction Difference:",
    mean_difference
)

print(
    "Maximum Prediction Difference:",
    maximum_difference
)

print(
    "Predictions Identical:",
    identical
)


# =====================================================
# 7. PREDICTION COMPARISON DATAFRAME
# =====================================================

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index,
        "composition"
    ].to_numpy(),

    "Actual Band Gap": y_test.to_numpy(),

    "Original Extra Trees": pred_a,

    "Step 20 General Model": pred_b,

    "Absolute Difference": difference

})


# =====================================================
# 8. BEST MODEL IDENTIFICATION
# =====================================================

print("\n========== BEST MODEL IDENTIFICATION ==========")


best_model_row = comparison_df.sort_values(
    by="MAE",
    ascending=True
).iloc[0]


best_model = best_model_row["Model"]


print("Lowest MAE Model:", best_model)

print(
    "Best MAE:",
    best_model_row["MAE"]
)

print(
    "Best RMSE:",
    best_model_row["RMSE"]
)

print(
    "Best R2:",
    best_model_row["R2 Score"]
)


# =====================================================
# 9. SAVE COMPARISON RESULTS
# =====================================================

print("\nSaving Results...")


comparison_df.to_csv(
    COMPARISON_PATH,
    index=False
)


prediction_df.to_csv(
    PREDICTION_PATH,
    index=False
)


# =====================================================
# 10. SAVE AUDIT REPORT
# =====================================================

report = {

    "step": 25,

    "dataset_samples": len(df),

    "input_features": X.shape[1],

    "test_samples": len(X_test),

    "test_unique_groups": int(
        test_groups.nunique()
    ),

    "group_separation": True,

    "models_compared": list(MODEL_PATHS.keys()),

    "prediction_consistency": True,

    "mean_absolute_prediction_difference": float(
        mean_difference
    ),

    "maximum_prediction_difference": float(
        maximum_difference
    ),

    "predictions_identical": bool(
        identical
    ),

    "best_model_by_mae": best_model,

    "selection_metric": "MAE",

    "original_champion_modified": False,

    "model_retrained": False,

    "audit_status": "COMPLETED"

}


with open(
    REPORT_PATH,
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# =====================================================
# 11. OUTPUT VERIFICATION
# =====================================================

print("\n========== OUTPUT VERIFICATION ==========")


output_files = [

    "step25_model_comparison.csv",

    "step25_prediction_comparison.csv",

    "step25_model_comparison_audit.json"

]


for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Output missing: {filename}"
        )


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)

print("STEP 25 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Test Samples:", len(X_test))

print("Input Features:", X.shape[1])

print("Group Separation: PASSED")

print("\nMODEL COMPARISON:")

print(
    comparison_df.to_string(index=False)
)

print("\nBest Model by MAE:", best_model)

print("Original Champion Model Preserved: YES")

print("Existing Models Modified: NO")

print("\nSTEP 25 COMPLETED SUCCESSFULLY")

print("=" * 60)