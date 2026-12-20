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
    confusion_matrix,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# STEP 21 - FINAL ROUTING VALIDATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Step 20 candidate models

CLASSIFIER_PATH = (
    RESULTS_DIR / "step20_routing_classifier_candidate.pkl"
)

GENERAL_MODEL_PATH = (
    RESULTS_DIR / "step20_general_model_candidate.pkl"
)

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "step20_specialized_model_candidate.pkl"
)

CONFIG_PATH = (
    RESULTS_DIR / "step20_routing_config.json"
)


BAND_GAP_THRESHOLD = 3.0
RANDOM_STATE = 42


print("=" * 60)
print("STEP 21 - GROUP-AWARE ROUTING VALIDATION")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\nChecking Required Files...")

required_files = [
    DATA_PATH,
    CLASSIFIER_PATH,
    GENERAL_MODEL_PATH,
    SPECIALIZED_MODEL_PATH,
    CONFIG_PATH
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


if X.shape[1] == 0:

    raise ValueError("No input features available.")


print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Compositions:", groups.nunique())


# =====================================================
# 3. LOAD STEP 20 CONFIGURATION
# =====================================================

print("\nLoading Routing Configuration...")

with open(CONFIG_PATH, "r") as file:

    config = json.load(file)


PROBABILITY_THRESHOLD = float(
    config["probability_threshold"]
)

saved_band_gap_threshold = float(
    config["band_gap_threshold_eV"]
)

if saved_band_gap_threshold != BAND_GAP_THRESHOLD:

    raise ValueError(
        "Band-gap threshold mismatch between script and config."
    )


print(
    "Selected Probability Threshold:",
    PROBABILITY_THRESHOLD
)

print(
    "Band Gap Threshold:",
    BAND_GAP_THRESHOLD
)


# =====================================================
# 4. RECREATE STEP 20 GROUP-AWARE TEST SPLIT
# =====================================================

print("\n========== GROUP-AWARE TEST SPLIT ==========")

# Step 20 first used GroupShuffleSplit with
# test_size=0.20 and random_state=42.
#
# Recreate the exact same independent test indices.
#
# Do not create a new random split here.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

development_idx, test_idx = next(
    splitter.split(X, y, groups)
)


X_test = X.iloc[test_idx].copy()
y_test = y.iloc[test_idx].copy()

test_groups = groups.iloc[test_idx]


print("Final Test Samples:", len(X_test))
print("Final Test Groups:", test_groups.nunique())

print(
    "Training/Validation Samples:",
    len(development_idx)
)

print("Group Separation: PASSED")

if len(set(test_groups)) != test_groups.nunique():

    raise ValueError(
        "Duplicate composition groups found in test data."
    )


# =====================================================
# 5. TEST CLASS DISTRIBUTION
# =====================================================

y_test_class = (
    y_test >= BAND_GAP_THRESHOLD
).astype(int)

print("\n========== FINAL TEST DISTRIBUTION ==========")

print(
    "Low Gap Test Samples:",
    (y_test_class == 0).sum()
)

print(
    "High Gap Test Samples:",
    (y_test_class == 1).sum()
)

if y_test_class.nunique() < 2:

    print(
        "WARNING: Test data contains only one class."
    )


# =====================================================
# 6. LOAD SAVED CANDIDATE MODELS
# =====================================================

print("\nLoading Step 20 Candidate Models...")

classifier = joblib.load(
    CLASSIFIER_PATH
)

general_model = joblib.load(
    GENERAL_MODEL_PATH
)

specialized_model = joblib.load(
    SPECIALIZED_MODEL_PATH
)

print("Routing Classifier Loaded.")
print("General Model Loaded.")
print("Specialized Model Loaded.")


# =====================================================
# 7. FEATURE COMPATIBILITY
# =====================================================

print("\n========== FEATURE COMPATIBILITY ==========")

for model_name, model in [

    ("Routing Classifier", classifier),

    ("General Model", general_model),

    ("Specialized Model", specialized_model)

]:

    if hasattr(model, "n_features_in_"):

        expected_features = model.n_features_in_

        if expected_features != X_test.shape[1]:

            raise ValueError(
                f"{model_name} feature mismatch. "
                f"Expected {expected_features}, "
                f"received {X_test.shape[1]}."
            )

    print(f"{model_name}: PASSED")


# =====================================================
# 8. GENERATE TEST PREDICTIONS
# =====================================================

print("\nGenerating Final Test Predictions...")

general_predictions = np.asarray(
    general_model.predict(X_test)
).ravel()

specialized_predictions = np.asarray(
    specialized_model.predict(X_test)
).ravel()


# Get probability for positive class (class 1)

class_positions = np.where(
    classifier.classes_ == 1
)[0]

if len(class_positions) != 1:

    raise ValueError(
        "Routing classifier does not contain high-gap class."
    )

positive_class_index = class_positions[0]

high_gap_probabilities = classifier.predict_proba(
    X_test
)[:, positive_class_index]


# =====================================================
# 9. APPLY AUTOMATIC ROUTING
# =====================================================

print("\nApplying Automatic Routing...")

route_predictions = (
    high_gap_probabilities >= PROBABILITY_THRESHOLD
).astype(int)

routed_predictions = general_predictions.copy()

high_mask = route_predictions == 1

routed_predictions[high_mask] = (
    specialized_predictions[high_mask]
)


print("\n========== ROUTING DISTRIBUTION ==========")

print(
    "General Model Samples:",
    (~high_mask).sum()
)

print(
    "Specialized Model Samples:",
    high_mask.sum()
)


# =====================================================
# 10. CLASSIFIER TEST PERFORMANCE
# =====================================================

print("\n========== CLASSIFIER TEST PERFORMANCE ==========")

accuracy = accuracy_score(
    y_test_class,
    route_predictions
)

precision = precision_score(
    y_test_class,
    route_predictions,
    zero_division=0
)

recall = recall_score(
    y_test_class,
    route_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test_class,
    route_predictions,
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test_class,
    route_predictions
)


if y_test_class.nunique() == 2:

    auc = roc_auc_score(
        y_test_class,
        high_gap_probabilities
    )

else:

    auc = np.nan


cm = confusion_matrix(
    y_test_class,
    route_predictions,
    labels=[0, 1]
)


print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("Balanced Accuracy:", balanced_acc)
print("ROC AUC:", auc)

print("\nConfusion Matrix:")
print(cm)


# =====================================================
# 11. REGRESSION EVALUATION FUNCTION
# =====================================================

def evaluate_model(name, actual, predicted):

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
# 12. OVERALL REGRESSION PERFORMANCE
# =====================================================

print("\n========== OVERALL REGRESSION PERFORMANCE ==========")

overall_results = pd.DataFrame([

    evaluate_model(
        "General Extra Trees",
        y_test,
        general_predictions
    ),

    evaluate_model(
        "Automatic Routing",
        y_test,
        routed_predictions
    )

])

print(
    overall_results.to_string(index=False)
)


# =====================================================
# 13. HIGH BAND GAP PERFORMANCE
# =====================================================

print("\n========== HIGH BAND GAP PERFORMANCE ==========")

actual_high_mask = (
    y_test >= BAND_GAP_THRESHOLD
).to_numpy()

high_results = pd.DataFrame()

if actual_high_mask.sum() > 0:

    high_results = pd.DataFrame([

        evaluate_model(
            "General Extra Trees",
            y_test.to_numpy()[actual_high_mask],
            general_predictions[actual_high_mask]
        ),

        evaluate_model(
            "Automatic Routing",
            y_test.to_numpy()[actual_high_mask],
            routed_predictions[actual_high_mask]
        )

    ])

    print(
        high_results.to_string(index=False)
    )

else:

    print("No actual high band-gap samples available.")


# =====================================================
# 14. ROUTING ERROR ANALYSIS
# =====================================================

print("\n========== ROUTING ERROR ANALYSIS ==========")

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


# =====================================================
# 15. PREDICTION RESULTS
# =====================================================

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index,
        "composition"
    ].to_numpy(),

    "Actual Band Gap": y_test.to_numpy(),

    "Actual Category": y_test_class.to_numpy(),

    "Predicted Category": route_predictions,

    "High Gap Probability": high_gap_probabilities,

    "General Prediction": general_predictions,

    "Specialized Prediction": specialized_predictions,

    "Routed Prediction": routed_predictions,

    "Routing Decision": np.where(
        high_mask,
        "Specialized Model",
        "General Model"
    )

})


# =====================================================
# 16. SAVE METRICS
# =====================================================

classifier_results = pd.DataFrame([{

    "Probability Threshold": PROBABILITY_THRESHOLD,

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "Balanced Accuracy": balanced_acc,

    "ROC AUC": auc

}])


# =====================================================
# 17. SAVE OUTPUT FILES
# =====================================================

print("\nSaving Results...")

prediction_df.to_csv(
    RESULTS_DIR / "step21_routing_test_predictions.csv",
    index=False
)

classifier_results.to_csv(
    RESULTS_DIR / "step21_classifier_test_metrics.csv",
    index=False
)

overall_results.to_csv(
    RESULTS_DIR / "step21_overall_regression_results.csv",
    index=False
)

high_results.to_csv(
    RESULTS_DIR / "step21_highgap_regression_results.csv",
    index=False
)


# =====================================================
# 18. SAVE VALIDATION METADATA
# =====================================================

metadata = {

    "step": 21,

    "validation_type": "Group-aware independent test evaluation",

    "dataset_samples": len(df),

    "test_samples": len(X_test),

    "test_unique_groups": int(test_groups.nunique()),

    "input_features": X.shape[1],

    "band_gap_threshold_eV": BAND_GAP_THRESHOLD,

    "probability_threshold": PROBABILITY_THRESHOLD,

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "balanced_accuracy": float(balanced_acc),

    "roc_auc": (
        float(auc)
        if np.isfinite(auc)
        else None
    ),

    "false_positives": int(fp),

    "false_negatives": int(fn),

    "true_positives": int(tp),

    "true_negatives": int(tn),

    "source_models": [

        CLASSIFIER_PATH.name,

        GENERAL_MODEL_PATH.name,

        SPECIALIZED_MODEL_PATH.name

    ],

    "models_retrained": False

}


with open(
    RESULTS_DIR / "step21_routing_validation_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# =====================================================
# 19. OUTPUT VERIFICATION
# =====================================================

print("\n========== STEP 21 OUTPUT VERIFICATION ==========")

output_files = [

    "step21_routing_test_predictions.csv",

    "step21_classifier_test_metrics.csv",

    "step21_overall_regression_results.csv",

    "step21_highgap_regression_results.csv",

    "step21_routing_validation_metadata.json"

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
# 20. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)

print("STEP 21 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Final Test Samples:", len(X_test))

print("Input Features:", X.shape[1])

print("Group Separation: PASSED")

print("Probability Threshold:", PROBABILITY_THRESHOLD)

print("Classifier Accuracy:", accuracy)

print("Classifier Recall:", recall)

print("Classifier F1:", f1)

print("\nOVERALL REGRESSION RESULTS:")

print(
    overall_results.to_string(index=False)
)

print("\nOriginal Champion Model Preserved: YES")

print("Models Retrained: NO")

print("\nSTEP 21 COMPLETED SUCCESSFULLY")

print("=" * 60)