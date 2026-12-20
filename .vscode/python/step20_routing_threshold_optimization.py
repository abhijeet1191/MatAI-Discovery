import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# STEP 20 - ROUTING THRESHOLD OPTIMIZATION
# =====================================================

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

THRESHOLD = 3.0

PROBABILITY_THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60
]

MINIMUM_HIGH_GAP_RECALL = 0.80

RANDOM_STATE = 42


print("=" * 60)
print("STEP 20 - GROUP-AWARE ROUTING THRESHOLD OPTIMIZATION")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\nChecking Required Files...")

for path in [
    DATA_PATH,
    GENERAL_MODEL_PATH,
    SPECIALIZED_MODEL_PATH
]:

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

y_class = (y >= THRESHOLD).astype(int)

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))
print("Unique Compositions:", groups.nunique())


# =====================================================
# 3. GROUP-AWARE TRAIN VALIDATION TEST SPLIT
# =====================================================

print("\n========== GROUP-AWARE DATA SPLIT ==========")

# First: 80% development data, 20% final test

splitter_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

development_idx, test_idx = next(
    splitter_1.split(X, y, groups)
)

X_development = X.iloc[development_idx]
X_test = X.iloc[test_idx]

y_development = y.iloc[development_idx]
y_test = y.iloc[test_idx]

groups_development = groups.iloc[development_idx]
groups_test = groups.iloc[test_idx]


# Second: 75% of development for training,
# 25% for validation = overall 60/20/20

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

y_train = y_development.iloc[train_relative_idx]
y_val = y_development.iloc[val_relative_idx]

groups_train = groups_development.iloc[train_relative_idx]
groups_val = groups_development.iloc[val_relative_idx]


overlap_train_val = set(groups_train) & set(groups_val)
overlap_train_test = set(groups_train) & set(groups_test)
overlap_val_test = set(groups_val) & set(groups_test)

total_overlap = (
    len(overlap_train_val)
    + len(overlap_train_test)
    + len(overlap_val_test)
)

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))

print("Training Groups:", groups_train.nunique())
print("Validation Groups:", groups_val.nunique())
print("Testing Groups:", groups_test.nunique())

print("Total Group Overlaps:", total_overlap)

if total_overlap > 0:
    raise ValueError("Group leakage detected!")

print("Group Separation: PASSED")


# =====================================================
# 4. CLASS DISTRIBUTION
# =====================================================

y_train_class = (y_train >= THRESHOLD).astype(int)
y_val_class = (y_val >= THRESHOLD).astype(int)
y_test_class = (y_test >= THRESHOLD).astype(int)

print("\n========== CLASS DISTRIBUTION ==========")

print("Training High Gap:", y_train_class.sum())
print("Validation High Gap:", y_val_class.sum())
print("Testing High Gap:", y_test_class.sum())

if y_train_class.nunique() < 2:
    raise ValueError("Training set contains only one class.")

if y_val_class.nunique() < 2:
    raise ValueError("Validation set contains only one class.")


# =====================================================
# 5. TRAIN ROUTING CLASSIFIER
# =====================================================

print("\nTraining Routing Classifier...")

classifier = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesClassifier(
        n_estimators=300,
        max_features=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))

])

classifier.fit(
    X_train,
    y_train_class
)

print("Routing Classifier Trained!")


# =====================================================
# 6. LOAD REGRESSION MODEL CONFIGURATIONS
# =====================================================

print("\nLoading Model Configurations...")

saved_general = joblib.load(
    GENERAL_MODEL_PATH
)

saved_specialized = joblib.load(
    SPECIALIZED_MODEL_PATH
)

general_model = clone(saved_general)
specialized_model = clone(saved_specialized)


# =====================================================
# 7. TRAIN REGRESSION MODELS
# =====================================================

print("\nTraining General Extra Trees...")

general_model.fit(
    X_train,
    y_train
)

high_train_mask = y_train >= THRESHOLD

X_high_train = X_train.loc[high_train_mask]
y_high_train = y_train.loc[high_train_mask]

if len(X_high_train) < 2:
    raise ValueError(
        "Insufficient high-gap training samples."
    )

print("High Gap Training Samples:", len(X_high_train))

print("\nTraining Specialized Model...")

specialized_model.fit(
    X_high_train,
    y_high_train
)

print("Regression Models Trained!")


# =====================================================
# 8. VALIDATION PREDICTIONS
# =====================================================

print("\nGenerating Validation Predictions...")

general_val_predictions = general_model.predict(X_val)

specialized_val_predictions = specialized_model.predict(X_val)

high_gap_probabilities = classifier.predict_proba(
    X_val
)[:, 1]

actual_val = y_val.to_numpy()
actual_val_class = y_val_class.to_numpy()

actual_high_mask = actual_val >= THRESHOLD


def evaluate_regression(actual, predicted):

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
        if len(actual) > 1
        else np.nan
    )

    return mae, rmse, r2


# =====================================================
# 9. THRESHOLD OPTIMIZATION
# =====================================================

print("\n========== THRESHOLD OPTIMIZATION ==========")

threshold_results = []

for probability_threshold in PROBABILITY_THRESHOLDS:

    route_predictions = (
        high_gap_probabilities >= probability_threshold
    ).astype(int)

    routed_predictions = general_val_predictions.copy()

    high_mask = route_predictions == 1

    routed_predictions[high_mask] = (
        specialized_val_predictions[high_mask]
    )

    precision = precision_score(
        actual_val_class,
        route_predictions,
        zero_division=0
    )

    recall = recall_score(
        actual_val_class,
        route_predictions,
        zero_division=0
    )

    f1 = f1_score(
        actual_val_class,
        route_predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        actual_val_class,
        route_predictions
    )

    accuracy = accuracy_score(
        actual_val_class,
        route_predictions
    )

    mae, rmse, r2 = evaluate_regression(
        actual_val,
        routed_predictions
    )

    if actual_high_mask.sum() > 0:

        high_mae = mean_absolute_error(
            actual_val[actual_high_mask],
            routed_predictions[actual_high_mask]
        )

    else:
        high_mae = np.nan

    threshold_results.append({

        "Probability Threshold": probability_threshold,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "Balanced Accuracy": balanced_acc,

        "Overall MAE": mae,

        "Overall RMSE": rmse,

        "Overall R2": r2,

        "High Gap MAE": high_mae,

        "Specialized Routed Samples": int(high_mask.sum())

    })


threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.to_string(index=False))

threshold_df.to_csv(
    RESULTS_DIR / "step20_threshold_comparison.csv",
    index=False
)


# =====================================================
# 10. SELECT BEST THRESHOLD
# =====================================================

eligible = threshold_df[
    threshold_df["Recall"] >= MINIMUM_HIGH_GAP_RECALL
]

if not eligible.empty:

    best_row = eligible.sort_values(
        by=["Overall MAE", "Overall RMSE"],
        ascending=True
    ).iloc[0]

    selection_status = (
        "Lowest validation MAE among thresholds "
        "with recall >= 0.80"
    )

else:

    best_row = threshold_df.sort_values(
        by=["F1 Score", "Overall MAE"],
        ascending=[False, True]
    ).iloc[0]

    selection_status = (
        "No threshold achieved recall >= 0.80. "
        "Best F1 selected provisionally."
    )


best_threshold = float(
    best_row["Probability Threshold"]
)

print("\n========== BEST THRESHOLD ==========")

print("Selected Threshold:", best_threshold)
print("Validation Recall:", best_row["Recall"])
print("Validation Precision:", best_row["Precision"])
print("Validation F1:", best_row["F1 Score"])
print("Validation MAE:", best_row["Overall MAE"])
print("Validation RMSE:", best_row["Overall RMSE"])

print("Selection Status:", selection_status)


# =====================================================
# 11. FINAL TEST EVALUATION
# =====================================================

print("\n========== FINAL TEST EVALUATION ==========")

general_test_predictions = general_model.predict(X_test)

specialized_test_predictions = specialized_model.predict(X_test)

test_probabilities = classifier.predict_proba(
    X_test
)[:, 1]

test_route_predictions = (
    test_probabilities >= best_threshold
).astype(int)

routed_test_predictions = general_test_predictions.copy()

test_high_mask = test_route_predictions == 1

routed_test_predictions[test_high_mask] = (
    specialized_test_predictions[test_high_mask]
)


general_metrics = evaluate_regression(
    y_test.to_numpy(),
    general_test_predictions
)

routed_metrics = evaluate_regression(
    y_test.to_numpy(),
    routed_test_predictions
)

final_comparison = pd.DataFrame([

    {
        "Model": "General Extra Trees",
        "MAE": general_metrics[0],
        "RMSE": general_metrics[1],
        "R2 Score": general_metrics[2]
    },

    {
        "Model": "Automatic Routing",
        "MAE": routed_metrics[0],
        "RMSE": routed_metrics[1],
        "R2 Score": routed_metrics[2]
    }

])

print(final_comparison.to_string(index=False))


# =====================================================
# 12. FINAL HIGH GAP PERFORMANCE
# =====================================================

print("\n========== FINAL HIGH GAP PERFORMANCE ==========")

test_actual = y_test.to_numpy()

actual_test_high_mask = test_actual >= THRESHOLD

high_gap_results = pd.DataFrame()

if actual_test_high_mask.sum() > 0:

    high_general = evaluate_regression(
        test_actual[actual_test_high_mask],
        general_test_predictions[actual_test_high_mask]
    )

    high_routed = evaluate_regression(
        test_actual[actual_test_high_mask],
        routed_test_predictions[actual_test_high_mask]
    )

    high_gap_results = pd.DataFrame([

        {
            "Model": "General Extra Trees",
            "MAE": high_general[0],
            "RMSE": high_general[1],
            "R2 Score": high_general[2]
        },

        {
            "Model": "Automatic Routing",
            "MAE": high_routed[0],
            "RMSE": high_routed[1],
            "R2 Score": high_routed[2]
        }

    ])

    print(high_gap_results.to_string(index=False))

else:

    print("No high-gap samples in final test set.")


# =====================================================
# 13. FINAL CLASSIFIER METRICS
# =====================================================

test_precision = precision_score(
    y_test_class,
    test_route_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test_class,
    test_route_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test_class,
    test_route_predictions,
    zero_division=0
)

test_balanced_accuracy = balanced_accuracy_score(
    y_test_class,
    test_route_predictions
)

test_accuracy = accuracy_score(
    y_test_class,
    test_route_predictions
)

test_classifier_metrics = pd.DataFrame([{

    "Selected Probability Threshold": best_threshold,

    "Accuracy": test_accuracy,

    "Precision": test_precision,

    "Recall": test_recall,

    "F1 Score": test_f1,

    "Balanced Accuracy": test_balanced_accuracy

}])


# =====================================================
# 14. SAVE FINAL PREDICTIONS
# =====================================================

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index,
        "composition"
    ].to_numpy(),

    "Actual Band Gap": test_actual,

    "Actual Category": y_test_class.to_numpy(),

    "Predicted Category": test_route_predictions,

    "High Gap Probability": test_probabilities,

    "General Prediction": general_test_predictions,

    "Specialized Prediction": specialized_test_predictions,

    "Routed Prediction": routed_test_predictions,

    "Routing Decision": np.where(
        test_high_mask,
        "Specialized Model",
        "General Model"
    )

})


# =====================================================
# 15. SAVE MODELS AND RESULTS
# =====================================================

print("\nSaving Results...")

threshold_df.to_csv(
    RESULTS_DIR / "step20_threshold_comparison.csv",
    index=False
)

final_comparison.to_csv(
    RESULTS_DIR / "step20_final_model_comparison.csv",
    index=False
)

high_gap_results.to_csv(
    RESULTS_DIR / "step20_final_highgap_results.csv",
    index=False
)

test_classifier_metrics.to_csv(
    RESULTS_DIR / "step20_classifier_metrics.csv",
    index=False
)

prediction_df.to_csv(
    RESULTS_DIR / "step20_final_predictions.csv",
    index=False
)

joblib.dump(
    classifier,
    RESULTS_DIR / "step20_routing_classifier_candidate.pkl"
)

joblib.dump(
    general_model,
    RESULTS_DIR / "step20_general_model_candidate.pkl"
)

joblib.dump(
    specialized_model,
    RESULTS_DIR / "step20_specialized_model_candidate.pkl"
)


# =====================================================
# 16. SAVE CONFIGURATION
# =====================================================

threshold_config = {

    "step": 20,

    "band_gap_threshold_eV": THRESHOLD,

    "probability_threshold": best_threshold,

    "minimum_high_gap_recall": MINIMUM_HIGH_GAP_RECALL,

    "selection_status": selection_status,

    "validation_recall": float(best_row["Recall"]),

    "validation_mae": float(best_row["Overall MAE"]),

    "test_accuracy": float(test_accuracy),

    "test_precision": float(test_precision),

    "test_recall": float(test_recall),

    "test_f1": float(test_f1),

    "group_overlap": total_overlap,

    "final_test_used_for_threshold_selection": False

}

with open(
    RESULTS_DIR / "step20_routing_config.json",
    "w"
) as file:

    json.dump(
        threshold_config,
        file,
        indent=4
    )


# =====================================================
# 17. OUTPUT VERIFICATION
# =====================================================

print("\n========== STEP 20 OUTPUT VERIFICATION ==========")

output_files = [

    "step20_threshold_comparison.csv",

    "step20_final_model_comparison.csv",

    "step20_final_highgap_results.csv",

    "step20_classifier_metrics.csv",

    "step20_final_predictions.csv",

    "step20_routing_classifier_candidate.pkl",

    "step20_general_model_candidate.pkl",

    "step20_specialized_model_candidate.pkl",

    "step20_routing_config.json"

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

print("STEP 20 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Final Test Samples:", len(X_test))

print("Group Overlap:", total_overlap)

print("Selected Probability Threshold:", best_threshold)

print("Final Test Recall:", test_recall)

print("Final Test F1:", test_f1)

print("\nFINAL MODEL COMPARISON:")

print(final_comparison.to_string(index=False))

print("\nOriginal Champion Model Preserved: YES")

print("Final Test Used for Threshold Selection: NO")

print("\nSTEP 20 COMPLETED SUCCESSFULLY")

print("=" * 60)