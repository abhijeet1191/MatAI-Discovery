import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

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
# STEP 19 - GROUP-AWARE AUTOMATIC ROUTING CLASSIFIER
# =====================================================

STEP = 19
RANDOM_STATE = 42
THRESHOLD = 3.0

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

GENERAL_MODEL_PATH = (
    BASE_DIR / "results" / "best_extra_trees_model.pkl"
)

SPECIALIZED_MODEL_PATH = (
    BASE_DIR / "results" / "step18_best_specialized_candidate.pkl"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 60)
print("STEP 19 - GROUP-AWARE ROUTING CLASSIFIER")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\nChecking Required Files...")

required_files = [
    DATA_PATH,
    GENERAL_MODEL_PATH,
    SPECIALIZED_MODEL_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    print(f"[OK] {file_path.name}")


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


df = df.dropna(
    subset=["gap expt", "composition"]
).copy()

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.dropna(subset=["gap expt"]).copy()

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

if groups.nunique() < 2:
    raise ValueError("Insufficient unique composition groups.")


print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Compositions:", groups.nunique())


# =====================================================
# 3. GROUP-AWARE TRAIN TEST SPLIT
# =====================================================

print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

overlap = set(train_groups) & set(test_groups)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("Training Unique Groups:", train_groups.nunique())
print("Testing Unique Groups:", test_groups.nunique())

print("Overlapping Groups:", len(overlap))

if len(overlap) > 0:
    raise ValueError("Group leakage detected!")

print("Group Separation: PASSED")


# =====================================================
# 4. CLASS GENERATION
# =====================================================

y_train_class = (
    y_train >= THRESHOLD
).astype(int)

y_test_class = (
    y_test >= THRESHOLD
).astype(int)

print("\n========== CLASS DISTRIBUTION ==========")

print(
    "Low Gap Training:",
    (y_train_class == 0).sum()
)

print(
    "High Gap Training:",
    (y_train_class == 1).sum()
)

print(
    "Low Gap Testing:",
    (y_test_class == 0).sum()
)

print(
    "High Gap Testing:",
    (y_test_class == 1).sum()
)

if y_train_class.nunique() < 2:
    raise ValueError(
        "Training data contains only one class."
    )


# =====================================================
# 5. TRAIN ROUTING CLASSIFIER
# =====================================================

print("\nTraining Routing Classifier...")

classifier = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "model",
        ExtraTreesClassifier(
            n_estimators=300,
            max_features=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

])

classifier.fit(
    X_train,
    y_train_class
)

print("Classifier Training Completed!")


# =====================================================
# 6. CLASSIFIER EVALUATION
# =====================================================

print("\n========== ROUTING CLASSIFIER RESULTS ==========")

route_predictions = classifier.predict(X_test)

route_probabilities = classifier.predict_proba(
    X_test
)[:, 1]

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
        route_probabilities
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
# 7. LOAD REGRESSION MODELS
# =====================================================

print("\nLoading Regression Models...")

general_model = joblib.load(
    GENERAL_MODEL_PATH
)

specialized_model = joblib.load(
    SPECIALIZED_MODEL_PATH
)

print("General Model Loaded.")
print("Specialized Model Loaded.")


# =====================================================
# 8. FEATURE COMPATIBILITY
# =====================================================

print("\n========== FEATURE COMPATIBILITY ==========")

for model_name, model in [
    ("General Model", general_model),
    ("Specialized Model", specialized_model)
]:

    if hasattr(model, "n_features_in_"):

        expected = model.n_features_in_

        if expected != X.shape[1]:

            raise ValueError(
                f"{model_name} expects {expected} features, "
                f"but dataset contains {X.shape[1]}."
            )

    print(f"{model_name}: PASSED")

print("Feature Compatibility: PASSED")


# =====================================================
# 9. GENERAL MODEL PREDICTIONS
# =====================================================

print("\nGenerating General Model Predictions...")

general_predictions = general_model.predict(
    X_test
)

general_predictions = np.asarray(
    general_predictions
).ravel()


# =====================================================
# 10. AUTOMATIC ROUTING
# =====================================================

print("\nApplying Automatic Routing...")

routed_predictions = general_predictions.copy()

high_mask = route_predictions == 1

print(
    "Samples routed to General Model:",
    (~high_mask).sum()
)

print(
    "Samples routed to Specialized Model:",
    high_mask.sum()
)

if high_mask.sum() > 0:

    specialized_predictions = specialized_model.predict(
        X_test.loc[high_mask]
    )

    routed_predictions[high_mask] = np.asarray(
        specialized_predictions
    ).ravel()


# =====================================================
# 11. REGRESSION EVALUATION FUNCTION
# =====================================================

def evaluate(name, actual, predicted):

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

    r2 = r2_score(
        actual,
        predicted
    ) if len(actual) > 1 else np.nan

    return {

        "Model": name,
        "Samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2

    }


# =====================================================
# 12. OVERALL ROUTING PERFORMANCE
# =====================================================

print("\n========== ROUTING PERFORMANCE ==========")

results = [

    evaluate(
        "General Extra Trees",
        y_test,
        general_predictions
    ),

    evaluate(
        "Automatic Routing",
        y_test,
        routed_predictions
    )

]

comparison_df = pd.DataFrame(results)

print(
    comparison_df.to_string(index=False)
)


# =====================================================
# 13. HIGH BAND GAP PERFORMANCE
# =====================================================

print("\n========== HIGH BAND GAP PERFORMANCE ==========")

actual_high_mask = (
    y_test >= THRESHOLD
).to_numpy()

high_df = pd.DataFrame()

if actual_high_mask.sum() > 0:

    high_results = [

        evaluate(
            "General Extra Trees",
            y_test.iloc[actual_high_mask],
            general_predictions[actual_high_mask]
        ),

        evaluate(
            "Automatic Routing",
            y_test.iloc[actual_high_mask],
            routed_predictions[actual_high_mask]
        )

    ]

    high_df = pd.DataFrame(high_results)

    print(
        high_df.to_string(index=False)
    )

else:

    print("No actual high band-gap samples in test set.")


# =====================================================
# 14. PREDICTION RESULTS
# =====================================================

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index,
        "composition"
    ].to_numpy(),

    "Actual Band Gap": y_test.to_numpy(),

    "Actual Category": y_test_class.to_numpy(),

    "Predicted Category": route_predictions,

    "High Gap Probability": route_probabilities,

    "General Prediction": general_predictions,

    "Routed Prediction": routed_predictions,

    "Routing Decision": np.where(
        high_mask,
        "Specialized Model",
        "General Model"
    )

})


# =====================================================
# 15. SAVE CLASSIFIER METRICS
# =====================================================

classifier_results = pd.DataFrame([{

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "Balanced Accuracy": balanced_acc,

    "ROC AUC": auc

}])


# =====================================================
# 16. SAVE ALL OUTPUTS
# =====================================================

print("\nSaving Results...")

prediction_df.to_csv(
    RESULTS_DIR / "step19_routing_predictions.csv",
    index=False
)

classifier_results.to_csv(
    RESULTS_DIR / "step19_routing_classifier_metrics.csv",
    index=False
)

comparison_df.to_csv(
    RESULTS_DIR / "step19_routing_comparison.csv",
    index=False
)

if not high_df.empty:

    high_df.to_csv(
        RESULTS_DIR / "step19_highgap_routing_results.csv",
        index=False
    )

joblib.dump(
    classifier,
    RESULTS_DIR / "step19_routing_classifier_candidate.pkl"
)


# =====================================================
# 17. SAVE METADATA
# =====================================================

metadata = {

    "step": STEP,

    "model": "ExtraTreesClassifier",

    "threshold": THRESHOLD,

    "features": list(X.columns),

    "total_samples": len(df),

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "overlapping_groups": len(overlap),

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "balanced_accuracy": float(balanced_acc),

    "roc_auc": (
        float(auc) if np.isfinite(auc) else None
    ),

    "general_model": GENERAL_MODEL_PATH.name,

    "specialized_model": SPECIALIZED_MODEL_PATH.name

}

with open(
    RESULTS_DIR / "step19_routing_metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


# =====================================================
# 18. OUTPUT VERIFICATION
# =====================================================

print("\n========== STEP 19 OUTPUT VERIFICATION ==========")

output_files = [

    "step19_routing_predictions.csv",

    "step19_routing_classifier_metrics.csv",

    "step19_routing_comparison.csv",

    "step19_routing_classifier_candidate.pkl",

    "step19_routing_metadata.json"

]

if not high_df.empty:

    output_files.append(
        "step19_highgap_routing_results.csv"
    )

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

print("STEP 19 - FINAL SUMMARY")

print("=" * 60)

print("Total Dataset Samples:", len(df))

print("Input Features:", X.shape[1])

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Group Overlap:", len(overlap))

print("Routing Classifier Accuracy:", accuracy)

print("Routing Classifier F1:", f1)

print("\nMODEL COMPARISON:")

print(
    comparison_df.to_string(index=False)
)

print("\nOriginal Model Preserved: YES")

print("Specialized Model Preserved: YES")

print("Routing Classifier Saved: YES")

print("\nSTEP 19 COMPLETED SUCCESSFULLY")

print("=" * 60)