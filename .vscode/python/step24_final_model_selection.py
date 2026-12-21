import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# STEP 24 - FINAL MODEL SELECTION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Step 20 models

ORIGINAL_CLASSIFIER_PATH = (
    RESULTS_DIR / "step20_routing_classifier_candidate.pkl"
)

GENERAL_MODEL_PATH = (
    RESULTS_DIR / "step20_general_model_candidate.pkl"
)

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "step20_specialized_model_candidate.pkl"
)


# Step 22 optimized classifier

OPTIMIZED_CLASSIFIER_PATH = (
    RESULTS_DIR / "step22_routing_classifier_candidate.pkl"
)


ORIGINAL_CONFIG_PATH = (
    RESULTS_DIR / "step20_routing_config.json"
)

OPTIMIZED_CONFIG_PATH = (
    RESULTS_DIR / "step22_routing_config.json"
)


COMPARISON_PATH = (
    RESULTS_DIR / "step24_model_selection_comparison.csv"
)

REPORT_PATH = (
    RESULTS_DIR / "step24_final_model_selection.json"
)


BAND_GAP_THRESHOLD = 3.0

RANDOM_STATE = 42


print("=" * 60)
print("STEP 24 - FINAL MODEL SELECTION")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\n========== FILE VALIDATION ==========")

required_files = {

    "Dataset": DATA_PATH,

    "Original Classifier": ORIGINAL_CLASSIFIER_PATH,

    "General Model": GENERAL_MODEL_PATH,

    "Specialized Model": SPECIALIZED_MODEL_PATH,

    "Optimized Classifier": OPTIMIZED_CLASSIFIER_PATH,

    "Original Configuration": ORIGINAL_CONFIG_PATH,

    "Optimized Configuration": OPTIMIZED_CONFIG_PATH

}


for name, path in required_files.items():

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
    col for col in required_columns
    if col not in df.columns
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

y_class = (
    y >= BAND_GAP_THRESHOLD
).astype(int)


print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Groups:", groups.nunique())


# =====================================================
# 3. RECREATE STEP 20 GROUP-AWARE SPLIT
# =====================================================

print("\n========== GROUP-AWARE DATA SPLIT ==========")


splitter_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)


development_idx, test_idx = next(
    splitter_1.split(
        X,
        y_class,
        groups
    )
)


X_development = X.iloc[development_idx]

y_development = y_class.iloc[development_idx]

groups_development = groups.iloc[development_idx]


splitter_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=RANDOM_STATE
)


train_relative_idx, val_relative_idx = next(
    splitter_2.split(
        X_development,
        y_development,
        groups_development
    )
)


X_train = X_development.iloc[train_relative_idx]

X_val = X_development.iloc[val_relative_idx]

y_val = y.iloc[X_val.index]

y_val_class = (
    y_val >= BAND_GAP_THRESHOLD
).astype(int)


groups_train = groups.iloc[X_train.index]

groups_val = groups.iloc[X_val.index]


overlap = (
    set(groups_train)
    & set(groups_val)
)


if overlap:

    raise ValueError(
        "Group leakage detected!"
    )


print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))

print("Training Groups:", groups_train.nunique())
print("Validation Groups:", groups_val.nunique())

print("Group Overlap:", len(overlap))
print("Group Separation: PASSED")


# =====================================================
# 4. LOAD CONFIGURATIONS
# =====================================================

print("\nLoading Routing Configurations...")


with open(
    ORIGINAL_CONFIG_PATH,
    "r"
) as file:

    original_config = json.load(file)


with open(
    OPTIMIZED_CONFIG_PATH,
    "r"
) as file:

    optimized_config = json.load(file)


original_threshold = float(
    original_config["probability_threshold"]
)

optimized_threshold = float(
    optimized_config["probability_threshold"]
)


print("Original Threshold:", original_threshold)

print("Optimized Threshold:", optimized_threshold)


# =====================================================
# 5. LOAD MODELS
# =====================================================

print("\nLoading Candidate Models...")


original_classifier = joblib.load(
    ORIGINAL_CLASSIFIER_PATH
)

optimized_classifier = joblib.load(
    OPTIMIZED_CLASSIFIER_PATH
)

general_model = joblib.load(
    GENERAL_MODEL_PATH
)

specialized_model = joblib.load(
    SPECIALIZED_MODEL_PATH
)


print("Original Classifier Loaded.")

print("Optimized Classifier Loaded.")

print("General Model Loaded.")

print("Specialized Model Loaded.")


# =====================================================
# 6. FEATURE COMPATIBILITY
# =====================================================

print("\n========== FEATURE COMPATIBILITY ==========")


models = {

    "Original Classifier": original_classifier,

    "Optimized Classifier": optimized_classifier,

    "General Model": general_model,

    "Specialized Model": specialized_model

}


for name, model in models.items():

    expected_features = getattr(
        model,
        "n_features_in_",
        None
    )

    if expected_features is not None:

        if expected_features != X.shape[1]:

            raise ValueError(
                f"{name} feature count mismatch."
            )


    feature_names = getattr(
        model,
        "feature_names_in_",
        None
    )

    if feature_names is not None:

        if list(feature_names) != list(X.columns):

            raise ValueError(
                f"{name} feature names/order mismatch."
            )


    print(f"{name}: PASSED")


# =====================================================
# 7. PREDICTION CONSISTENCY
# =====================================================

print("\n========== PREDICTION CONSISTENCY ==========")


sample = X_val.iloc[:10]


for name, model in models.items():

    prediction_1 = model.predict(sample)

    prediction_2 = model.predict(sample)

    consistent = np.allclose(
        prediction_1,
        prediction_2
    )

    print(f"{name}: {consistent}")

    if not consistent:

        raise ValueError(
            f"{name} prediction consistency failed."
        )


# =====================================================
# 8. GENERATE VALIDATION PREDICTIONS
# =====================================================

print("\nGenerating Validation Predictions...")


general_predictions = general_model.predict(
    X_val
)


specialized_predictions = specialized_model.predict(
    X_val
)


original_probabilities = (
    original_classifier.predict_proba(X_val)[:, 1]
)


optimized_probabilities = (
    optimized_classifier.predict_proba(X_val)[:, 1]
)


original_routes = (
    original_probabilities >= original_threshold
)


optimized_routes = (
    optimized_probabilities >= optimized_threshold
)


original_routed_predictions = general_predictions.copy()

original_routed_predictions[original_routes] = (
    specialized_predictions[original_routes]
)


optimized_routed_predictions = general_predictions.copy()

optimized_routed_predictions[optimized_routes] = (
    specialized_predictions[optimized_routes]
)


# =====================================================
# 9. REGRESSION EVALUATION
# =====================================================

def evaluate_regression(
    name,
    actual,
    predicted
):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    return {

        "Model": name,

        "Samples": len(actual),

        "MAE": mean_absolute_error(
            actual,
            predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),

        "R2 Score": (
            r2_score(actual, predicted)
            if len(actual) > 1
            else np.nan
        )

    }


print("\n========== OVERALL MODEL COMPARISON ==========")


overall_results = pd.DataFrame([

    evaluate_regression(
        "General Extra Trees",
        y_val,
        general_predictions
    ),

    evaluate_regression(
        "Original Routing",
        y_val,
        original_routed_predictions
    ),

    evaluate_regression(
        "Optimized Routing",
        y_val,
        optimized_routed_predictions
    )

])


print(
    overall_results.to_string(index=False)
)


# =====================================================
# 10. HIGH BAND GAP COMPARISON
# =====================================================

print("\n========== HIGH BAND GAP COMPARISON ==========")


high_mask = (
    y_val >= BAND_GAP_THRESHOLD
).to_numpy()


if high_mask.sum() > 1:

    high_results = pd.DataFrame([

        evaluate_regression(
            "General Extra Trees",
            y_val.to_numpy()[high_mask],
            general_predictions[high_mask]
        ),

        evaluate_regression(
            "Original Routing",
            y_val.to_numpy()[high_mask],
            original_routed_predictions[high_mask]
        ),

        evaluate_regression(
            "Optimized Routing",
            y_val.to_numpy()[high_mask],
            optimized_routed_predictions[high_mask]
        )

    ])

    print(
        high_results.to_string(index=False)
    )

else:

    high_results = pd.DataFrame()

    print("Insufficient high-gap validation samples.")


# =====================================================
# 11. CLASSIFIER COMPARISON
# =====================================================

print("\n========== CLASSIFIER COMPARISON ==========")


classifier_results = pd.DataFrame([

    {

        "Model": "Original Classifier",

        "Threshold": original_threshold,

        "Accuracy": accuracy_score(
            y_val_class,
            original_routes
        ),

        "Precision": precision_score(
            y_val_class,
            original_routes,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val_class,
            original_routes,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_val_class,
            original_routes,
            zero_division=0
        )

    },

    {

        "Model": "Optimized Classifier",

        "Threshold": optimized_threshold,

        "Accuracy": accuracy_score(
            y_val_class,
            optimized_routes,
        ),

        "Precision": precision_score(
            y_val_class,
            optimized_routes,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val_class,
            optimized_routes,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_val_class,
            optimized_routes,
            zero_division=0
        )

    }

])


print(
    classifier_results.to_string(index=False)
)


# =====================================================
# 12. HIGH-GAP ROUTING ANALYSIS
# =====================================================

print("\n========== HIGH GAP ROUTING ANALYSIS ==========")


routing_analysis = pd.DataFrame([

    {

        "Model": "Original Routing",

        "Specialized Samples": int(
            original_routes.sum()
        ),

        "Actual High Gap Samples": int(
            y_val_class.sum()
        )

    },

    {

        "Model": "Optimized Routing",

        "Specialized Samples": int(
            optimized_routes.sum()
        ),

        "Actual High Gap Samples": int(
            y_val_class.sum()
        )

    }

])


print(
    routing_analysis.to_string(index=False)
)


# =====================================================
# 13. MODEL SELECTION
# =====================================================

print("\n========== FINAL MODEL SELECTION ==========")


# Primary selection criterion:
# Lowest validation MAE.
#
# High-gap MAE is retained as a separate
# diagnostic criterion.


best_overall = overall_results.sort_values(
    "MAE",
    ascending=True
).iloc[0]


selected_model = best_overall["Model"]


selected_highgap = None

if not high_results.empty:

    selected_highgap = (
        high_results.sort_values(
            "MAE",
            ascending=True
        ).iloc[0]["Model"]
    )


print("Overall Selected Model:", selected_model)

print("Selection Metric: Lowest Validation MAE")

print("High Gap Best Model:", selected_highgap)


selection_status = {

    "overall_selected_model": selected_model,

    "selection_metric": "Lowest validation MAE",

    "high_gap_best_model": selected_highgap,

    "selected_classifier": (
        "Optimized Classifier"
        if selected_model == "Optimized Routing"
        else "Original Classifier"
        if selected_model == "Original Routing"
        else "Not Applicable"
    ),

    "validation_only_selection": True,

    "final_test_used_for_selection": False,

    "original_champion_preserved": True

}


# =====================================================
# 14. SAVE COMPARISON RESULTS
# =====================================================

print("\nSaving Results...")


overall_results.to_csv(
    RESULTS_DIR / "step24_model_selection_comparison.csv",
    index=False
)


classifier_results.to_csv(
    RESULTS_DIR / "step24_classifier_comparison.csv",
    index=False
)


if not high_results.empty:

    high_results.to_csv(
        RESULTS_DIR / "step24_highgap_comparison.csv",
        index=False
    )


routing_analysis.to_csv(
    RESULTS_DIR / "step24_routing_analysis.csv",
    index=False
)


# =====================================================
# 15. SAVE FINAL SELECTION REPORT
# =====================================================

report = {

    "step": 24,

    "project": "MatAI Discovery",

    "dataset_samples": len(df),

    "input_features": X.shape[1],

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "final_test_samples": 921,

    "group_overlap": len(overlap),

    "overall_selected_model": selected_model,

    "selection_metric": "Lowest validation MAE",

    "high_gap_best_model": selected_highgap,

    "original_probability_threshold": original_threshold,

    "optimized_probability_threshold": optimized_threshold,

    "original_champion_preserved": True,

    "final_test_used_for_selection": False,

    "model_retrained": False,

    "selection_status": "COMPLETED"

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
# 16. OUTPUT VERIFICATION
# =====================================================

print("\n========== STEP 24 OUTPUT VERIFICATION ==========")


output_files = [

    "step24_model_selection_comparison.csv",

    "step24_classifier_comparison.csv",

    "step24_highgap_comparison.csv",

    "step24_routing_analysis.csv",

    "step24_final_model_selection.json"

]


for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Missing output: {filename}"
        )


# =====================================================
# 17. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)

print("STEP 24 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Group Overlap:", len(overlap))

print("\nOVERALL COMPARISON:")

print(
    overall_results.to_string(index=False)
)

print("\nHIGH GAP COMPARISON:")

if not high_results.empty:

    print(
        high_results.to_string(index=False)
    )

print("\nOverall Selected Model:", selected_model)

print("High Gap Best Model:", selected_highgap)

print("Original Champion Preserved: YES")

print("Final Test Used for Selection: NO")

print("\nSTEP 24 COMPLETED SUCCESSFULLY")

print("=" * 60)