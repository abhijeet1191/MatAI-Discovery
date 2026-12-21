import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# STEP 23 - FINAL ROUTING EVALUATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Step 20 original routing classifier
ORIGINAL_CLASSIFIER_PATH = (
    RESULTS_DIR / "step20_routing_classifier_candidate.pkl"
)

# Step 22 optimized routing classifier
OPTIMIZED_CLASSIFIER_PATH = (
    RESULTS_DIR / "step22_routing_classifier_candidate.pkl"
)

# Step 20 regression models
GENERAL_MODEL_PATH = (
    RESULTS_DIR / "step20_general_model_candidate.pkl"
)

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "step20_specialized_model_candidate.pkl"
)

# Routing configurations
ORIGINAL_CONFIG_PATH = (
    RESULTS_DIR / "step20_routing_config.json"
)

OPTIMIZED_CONFIG_PATH = (
    RESULTS_DIR / "step22_routing_config.json"
)


BAND_GAP_THRESHOLD = 3.0
RANDOM_STATE = 42


print("=" * 60)
print("STEP 23 - FINAL ROUTING EVALUATION")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\nChecking Required Files...")

required_files = [

    DATA_PATH,

    ORIGINAL_CLASSIFIER_PATH,

    OPTIMIZED_CLASSIFIER_PATH,

    GENERAL_MODEL_PATH,

    SPECIALIZED_MODEL_PATH,

    ORIGINAL_CONFIG_PATH,

    OPTIMIZED_CONFIG_PATH

]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print("[OK]", path.name)


# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "gap expt",
    "composition",
    "reduced_formula"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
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

y = df["gap expt"]

groups = df["composition"].astype(str)

y_class = (
    y >= BAND_GAP_THRESHOLD
).astype(int)


print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Compositions:", groups.nunique())


# =====================================================
# 3. LOAD ROUTING CONFIGURATIONS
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


if float(
    original_config["band_gap_threshold_eV"]
) != BAND_GAP_THRESHOLD:

    raise ValueError(
        "Original band-gap threshold mismatch."
    )


if float(
    optimized_config["band_gap_threshold_eV"]
) != BAND_GAP_THRESHOLD:

    raise ValueError(
        "Optimized band-gap threshold mismatch."
    )


original_threshold = float(
    original_config["probability_threshold"]
)

optimized_threshold = float(
    optimized_config["probability_threshold"]
)


print(
    "Original Probability Threshold:",
    original_threshold
)

print(
    "Optimized Probability Threshold:",
    optimized_threshold
)


# =====================================================
# 4. RECREATE STEP 20 GROUP-AWARE SPLIT
# =====================================================

print("\n========== GROUP-AWARE DATA SPLIT ==========")

# Step 20:
# First split: 80% development, 20% final test.
# Second split: 75% training, 25% validation
# from development data.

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

X_test = X.iloc[test_idx]


groups_train = groups_development.iloc[train_relative_idx]

groups_val = groups_development.iloc[val_relative_idx]

groups_test = groups.iloc[test_idx]


# Check all group overlaps

overlap_train_val = (
    set(groups_train) & set(groups_val)
)

overlap_train_test = (
    set(groups_train) & set(groups_test)
)

overlap_val_test = (
    set(groups_val) & set(groups_test)
)

total_overlap = (
    len(overlap_train_val)
    + len(overlap_train_test)
    + len(overlap_val_test)
)


if total_overlap > 0:

    raise ValueError(
        "Group leakage detected between splits."
    )


print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))

print("Training Groups:", groups_train.nunique())
print("Validation Groups:", groups_val.nunique())
print("Testing Groups:", groups_test.nunique())

print("Total Group Overlaps:", total_overlap)

print("Group Separation: PASSED")


# =====================================================
# 5. TEST DATA DISTRIBUTION
# =====================================================

y_test = y.iloc[test_idx]

y_test_class = (
    y_test >= BAND_GAP_THRESHOLD
).astype(int)


print("\n========== FINAL TEST DISTRIBUTION ==========")

print(
    "Low Gap Test:",
    (y_test_class == 0).sum()
)

print(
    "High Gap Test:",
    (y_test_class == 1).sum()
)


if y_test_class.nunique() < 2:

    raise ValueError(
        "Final test data must contain both classes."
    )


# =====================================================
# 6. LOAD SAVED MODELS
# =====================================================

print("\nLoading Saved Models...")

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
# 7. FEATURE COMPATIBILITY
# =====================================================

print("\n========== FEATURE COMPATIBILITY ==========")

for model_name, model in [

    ("Original Classifier", original_classifier),

    ("Optimized Classifier", optimized_classifier),

    ("General Model", general_model),

    ("Specialized Model", specialized_model)

]:

    if hasattr(model, "n_features_in_"):

        expected = model.n_features_in_

        if expected != X_test.shape[1]:

            raise ValueError(
                f"{model_name} feature mismatch: "
                f"expected {expected}, "
                f"received {X_test.shape[1]}"
            )

    print(f"{model_name}: PASSED")


# =====================================================
# 8. GENERATE PREDICTIONS
# =====================================================

print("\nGenerating Final Test Predictions...")

original_probabilities = (
    original_classifier.predict_proba(X_test)[:, 1]
)

optimized_probabilities = (
    optimized_classifier.predict_proba(X_test)[:, 1]
)


general_predictions = np.asarray(
    general_model.predict(X_test)
).ravel()


specialized_predictions = np.asarray(
    specialized_model.predict(X_test)
).ravel()


# =====================================================
# 9. APPLY ROUTING
# =====================================================

print("\nApplying Original Routing...")

original_routes = (
    original_probabilities >= original_threshold
)

original_routed_predictions = (
    general_predictions.copy()
)

original_routed_predictions[original_routes] = (
    specialized_predictions[original_routes]
)


print("Applying Optimized Routing...")

optimized_routes = (
    optimized_probabilities >= optimized_threshold
)

optimized_routed_predictions = (
    general_predictions.copy()
)

optimized_routed_predictions[optimized_routes] = (
    specialized_predictions[optimized_routes]
)


print("\n========== ROUTING DISTRIBUTION ==========")

print(
    "Original Specialized Samples:",
    original_routes.sum()
)

print(
    "Optimized Specialized Samples:",
    optimized_routes.sum()
)


# =====================================================
# 10. CLASSIFICATION METRICS
# =====================================================

def classification_metrics(
    name,
    actual,
    predicted,
    probabilities
):

    auc = roc_auc_score(
        actual,
        probabilities
    ) if len(np.unique(actual)) == 2 else np.nan

    return {

        "Classifier": name,

        "Accuracy": accuracy_score(
            actual,
            predicted
        ),

        "Precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "F1 Score": f1_score(
            actual,
            predicted,
            zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            actual,
            predicted
        ),

        "ROC AUC": auc,

        "Specialized Samples": int(
            np.sum(predicted)
        )

    }


classifier_results = pd.DataFrame([

    classification_metrics(
        "Original Classifier",
        y_test_class,
        original_routes.astype(int),
        original_probabilities
    ),

    classification_metrics(
        "Optimized Classifier",
        y_test_class,
        optimized_routes.astype(int),
        optimized_probabilities
    )

])


print("\n========== CLASSIFIER TEST COMPARISON ==========")

print(
    classifier_results.to_string(index=False)
)


# =====================================================
# 11. REGRESSION METRICS
# =====================================================

def regression_metrics(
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


# =====================================================
# 12. OVERALL REGRESSION COMPARISON
# =====================================================

overall_results = pd.DataFrame([

    regression_metrics(
        "General Extra Trees",
        y_test,
        general_predictions
    ),

    regression_metrics(
        "Original Routing",
        y_test,
        original_routed_predictions
    ),

    regression_metrics(
        "Optimized Routing",
        y_test,
        optimized_routed_predictions
    )

])


print("\n========== OVERALL REGRESSION COMPARISON ==========")

print(
    overall_results.to_string(index=False)
)


# =====================================================
# 13. HIGH BAND GAP COMPARISON
# =====================================================

print("\n========== HIGH BAND GAP COMPARISON ==========")

high_mask = (
    y_test >= BAND_GAP_THRESHOLD
).to_numpy()


if high_mask.sum() > 0:

    high_results = pd.DataFrame([

        regression_metrics(
            "General Extra Trees",
            y_test.to_numpy()[high_mask],
            general_predictions[high_mask]
        ),

        regression_metrics(
            "Original Routing",
            y_test.to_numpy()[high_mask],
            original_routed_predictions[high_mask]
        ),

        regression_metrics(
            "Optimized Routing",
            y_test.to_numpy()[high_mask],
            optimized_routed_predictions[high_mask]
        )

    ])

    print(
        high_results.to_string(index=False)
    )

else:

    high_results = pd.DataFrame()

    print("No high-gap test samples available.")


# =====================================================
# 14. CONFUSION MATRICES
# =====================================================

original_cm = confusion_matrix(
    y_test_class,
    original_routes.astype(int),
    labels=[0, 1]
)


optimized_cm = confusion_matrix(
    y_test_class,
    optimized_routes.astype(int),
    labels=[0, 1]
)


print("\n========== ORIGINAL CONFUSION MATRIX ==========")

print(original_cm)


print("\n========== OPTIMIZED CONFUSION MATRIX ==========")

print(optimized_cm)


confusion_df = pd.DataFrame([

    {

        "Model": "Original",

        "TN": original_cm[0, 0],

        "FP": original_cm[0, 1],

        "FN": original_cm[1, 0],

        "TP": original_cm[1, 1]

    },

    {

        "Model": "Optimized",

        "TN": optimized_cm[0, 0],

        "FP": optimized_cm[0, 1],

        "FN": optimized_cm[1, 0],

        "TP": optimized_cm[1, 1]

    }

])


# =====================================================
# 15. PREDICTION DATAFRAME
# =====================================================

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index,
        "composition"
    ].to_numpy(),

    "Actual Band Gap": y_test.to_numpy(),

    "Actual Category": y_test_class.to_numpy(),

    "Original Probability": original_probabilities,

    "Optimized Probability": optimized_probabilities,

    "Original Routing": np.where(
        original_routes,
        "Specialized Model",
        "General Model"
    ),

    "Optimized Routing": np.where(
        optimized_routes,
        "Specialized Model",
        "General Model"
    ),

    "General Prediction": general_predictions,

    "Original Routed Prediction": original_routed_predictions,

    "Optimized Routed Prediction": optimized_routed_predictions

})


# =====================================================
# 16. SAVE RESULTS
# =====================================================

print("\nSaving Results...")


prediction_df.to_csv(
    RESULTS_DIR / "step23_final_routing_predictions.csv",
    index=False
)


classifier_results.to_csv(
    RESULTS_DIR / "step23_classifier_comparison.csv",
    index=False
)


overall_results.to_csv(
    RESULTS_DIR / "step23_overall_model_comparison.csv",
    index=False
)


high_results.to_csv(
    RESULTS_DIR / "step23_highgap_model_comparison.csv",
    index=False
)


confusion_df.to_csv(
    RESULTS_DIR / "step23_confusion_matrices.csv",
    index=False
)


# =====================================================
# 17. SAVE METADATA
# =====================================================

metadata = {

    "step": 23,

    "total_samples": len(df),

    "input_features": X.shape[1],

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "final_test_samples": len(X_test),

    "group_overlap": total_overlap,

    "band_gap_threshold_eV": BAND_GAP_THRESHOLD,

    "original_probability_threshold": original_threshold,

    "optimized_probability_threshold": optimized_threshold,

    "original_classifier_f1": float(
        classifier_results.iloc[0]["F1 Score"]
    ),

    "optimized_classifier_f1": float(
        classifier_results.iloc[1]["F1 Score"]
    ),

    "final_test_used_for_optimization": False,

    "original_champion_preserved": True

}


with open(
    RESULTS_DIR / "step23_final_routing_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# =====================================================
# 18. OUTPUT VERIFICATION
# =====================================================

print("\n========== STEP 23 OUTPUT VERIFICATION ==========")

output_files = [

    "step23_final_routing_predictions.csv",

    "step23_classifier_comparison.csv",

    "step23_overall_model_comparison.csv",

    "step23_highgap_model_comparison.csv",

    "step23_confusion_matrices.csv",

    "step23_final_routing_metadata.json"

]


for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Missing output file: {filename}"
        )


# =====================================================
# 19. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)

print("STEP 23 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Final Test Samples:", len(X_test))

print("Group Overlap:", total_overlap)

print("Original Threshold:", original_threshold)

print("Optimized Threshold:", optimized_threshold)


print("\nCLASSIFIER COMPARISON:")

print(
    classifier_results.to_string(index=False)
)


print("\nOVERALL REGRESSION COMPARISON:")

print(
    overall_results.to_string(index=False)
)


print("\nHIGH GAP REGRESSION COMPARISON:")

if not high_results.empty:

    print(
        high_results.to_string(index=False)
    )

print("\nOriginal Champion Model Preserved: YES")

print("Final Test Used for Optimization: NO")

print("\nSTEP 23 COMPLETED SUCCESSFULLY")

print("=" * 60)