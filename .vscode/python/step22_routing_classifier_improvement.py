import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from scipy.stats import randint

from sklearn.model_selection import (
    GroupShuffleSplit,
    RandomizedSearchCV,
    StratifiedGroupKFold
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    roc_auc_score
)


# =====================================================
# STEP 22 - ROUTING CLASSIFIER IMPROVEMENT
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Step 20 baseline classifier
BASELINE_CLASSIFIER_PATH = (
    RESULTS_DIR / "step20_routing_classifier_candidate.pkl"
)

BAND_GAP_THRESHOLD = 3.0

MINIMUM_RECALL = 0.80

PROBABILITY_THRESHOLDS = np.arange(
    0.15, 0.651, 0.025
)

RANDOM_STATE = 42


print("=" * 60)
print("STEP 22 - ROUTING CLASSIFIER IMPROVEMENT")
print("=" * 60)


# =====================================================
# 1. FILE VALIDATION
# =====================================================

print("\nChecking Required Files...")

for path in [
    DATA_PATH,
    BASELINE_CLASSIFIER_PATH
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

y_class = (
    y >= BAND_GAP_THRESHOLD
).astype(int)


print("Dataset Shape:", df.shape)
print("Features:", X.shape[1])
print("Total Samples:", len(X))
print("Unique Groups:", groups.nunique())

if y_class.nunique() < 2:
    raise ValueError("Dataset contains only one class.")


# =====================================================
# 3. RECREATE STEP 20 DATA SPLIT
# =====================================================

print("\n========== GROUP-AWARE DATA SPLIT ==========")

# Same first split as Step 20

splitter_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

development_idx, test_idx = next(
    splitter_1.split(X, y_class, groups)
)

X_development = X.iloc[development_idx]
y_development = y_class.iloc[development_idx]

groups_development = groups.iloc[development_idx]

X_test = X.iloc[test_idx]
y_test = y_class.iloc[test_idx]


# Same second split as Step 20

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

groups_test = groups.iloc[test_idx]


overlap_train_val = set(groups_train) & set(groups_val)
overlap_train_test = set(groups_train) & set(groups_test)
overlap_val_test = set(groups_val) & set(groups_test)

total_overlap = (
    len(overlap_train_val)
    + len(overlap_train_test)
    + len(overlap_val_test)
)

if total_overlap > 0:

    raise ValueError(
        "Group leakage detected between data splits."
    )


print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))

print("Training High Gap:", int(y_train.sum()))
print("Validation High Gap:", int(y_val.sum()))
print("Test High Gap:", int(y_test.sum()))

print("Group Overlap:", total_overlap)
print("Group Separation: PASSED")


if y_train.nunique() < 2:
    raise ValueError("Training data contains only one class.")

if y_val.nunique() < 2:
    raise ValueError("Validation data contains only one class.")


# =====================================================
# 4. LOAD BASELINE CLASSIFIER
# =====================================================

print("\nLoading Step 20 Baseline Classifier...")

baseline_classifier = joblib.load(
    BASELINE_CLASSIFIER_PATH
)

if hasattr(baseline_classifier, "n_features_in_"):

    if baseline_classifier.n_features_in_ != X.shape[1]:

        raise ValueError(
            "Baseline classifier feature count mismatch."
        )

print("Baseline Classifier Loaded Successfully.")


# =====================================================
# 5. DEFINE OPTIMIZATION PIPELINE
# =====================================================

pipeline = Pipeline([

    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "model",
        ExtraTreesClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    )

])


# =====================================================
# 6. HYPERPARAMETER SEARCH SPACE
# =====================================================

param_distributions = {

    "model__n_estimators": [
        200,
        300,
        500
    ],

    "model__max_depth": [
        None,
        10,
        20,
        30
    ],

    "model__min_samples_split": randint(
        2,
        15
    ),

    "model__min_samples_leaf": randint(
        1,
        8
    ),

    "model__max_features": [
        "sqrt",
        0.7,
        1.0
    ],

    "model__class_weight": [
        "balanced",
        "balanced_subsample",
        None
    ]

}


# =====================================================
# 7. GROUP-AWARE CROSS VALIDATION
# =====================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=param_distributions,

    n_iter=25,

    scoring="f1",

    cv=cv,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    verbose=1,

    refit=True,

    error_score="raise"

)


# =====================================================
# 8. TRAIN OPTIMIZED CLASSIFIER
# =====================================================

print("\nStarting Routing Classifier Optimization...")

search.fit(
    X_train,
    y_train,
    groups=groups_train
)

best_classifier = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Group CV F1:")
print(search.best_score_)


# =====================================================
# 9. VALIDATION PROBABILITIES
# =====================================================

print("\nGenerating Validation Probabilities...")

val_probabilities = best_classifier.predict_proba(
    X_val
)[:, 1]


# =====================================================
# 10. THRESHOLD OPTIMIZATION
# =====================================================

print("\n========== THRESHOLD OPTIMIZATION ==========")

threshold_results = []

for threshold in PROBABILITY_THRESHOLDS:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        predictions
    )

    threshold_results.append({

        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y_val,
            predictions
        ),

        "Precision": precision,

        "Recall": recall,

        "F1": f1,

        "Balanced Accuracy": balanced_acc,

        "Routed Samples": int(predictions.sum())

    })


threshold_df = pd.DataFrame(
    threshold_results
)

print(
    threshold_df.to_string(index=False)
)

threshold_df.to_csv(
    RESULTS_DIR / "step22_threshold_results.csv",
    index=False
)


# =====================================================
# 11. SELECT BEST THRESHOLD
# =====================================================

eligible = threshold_df[
    threshold_df["Recall"] >= MINIMUM_RECALL
]

if not eligible.empty:

    best_row = eligible.sort_values(
        ["F1", "Precision"],
        ascending=False
    ).iloc[0]

    status = "Recall target achieved"

else:

    best_row = threshold_df.sort_values(
        ["F1", "Precision"],
        ascending=False
    ).iloc[0]

    status = "Recall target not achieved; best F1 selected provisionally"


best_threshold = float(
    best_row["Threshold"]
)


print("\n========== SELECTED THRESHOLD ==========")

print("Threshold:", best_threshold)

print("Precision:", best_row["Precision"])

print("Recall:", best_row["Recall"])

print("F1:", best_row["F1"])

print("Balanced Accuracy:", best_row["Balanced Accuracy"])

print("Status:", status)


# =====================================================
# 12. BASELINE VALIDATION PERFORMANCE
# =====================================================

print("\nEvaluating Baseline Classifier...")

baseline_probabilities = baseline_classifier.predict_proba(
    X_val
)[:, 1]

baseline_predictions = (
    baseline_probabilities >= 0.50
).astype(int)


# =====================================================
# 13. OPTIMIZED VALIDATION PERFORMANCE
# =====================================================

optimized_predictions = (
    val_probabilities >= best_threshold
).astype(int)


# =====================================================
# 14. BASELINE VS OPTIMIZED COMPARISON
# =====================================================

comparison = pd.DataFrame([

    {

        "Model": "Baseline Classifier",

        "Threshold": 0.50,

        "Accuracy": accuracy_score(
            y_val,
            baseline_predictions
        ),

        "Precision": precision_score(
            y_val,
            baseline_predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            baseline_predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_val,
            baseline_predictions,
            zero_division=0
        )

    },

    {

        "Model": "Optimized Classifier",

        "Threshold": best_threshold,

        "Accuracy": accuracy_score(
            y_val,
            optimized_predictions
        ),

        "Precision": precision_score(
            y_val,
            optimized_predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            optimized_predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_val,
            optimized_predictions,
            zero_division=0
        )

    }

])


print("\n========== CLASSIFIER COMPARISON ==========")

print(
    comparison.to_string(index=False)
)

comparison.to_csv(
    RESULTS_DIR / "step22_classifier_comparison.csv",
    index=False
)


# =====================================================
# 15. SAVE OPTIMIZED CLASSIFIER
# =====================================================

print("\nSaving Optimized Classifier...")

joblib.dump(
    best_classifier,
    RESULTS_DIR / "step22_routing_classifier_candidate.pkl"
)


# =====================================================
# 16. SAVE ROUTING CONFIGURATION
# =====================================================

config = {

    "step": 22,

    "band_gap_threshold_eV": BAND_GAP_THRESHOLD,

    "probability_threshold": best_threshold,

    "minimum_recall_target": MINIMUM_RECALL,

    "validation_recall": float(
        best_row["Recall"]
    ),

    "validation_precision": float(
        best_row["Precision"]
    ),

    "validation_f1": float(
        best_row["F1"]
    ),

    "best_group_cv_f1": float(
        search.best_score_
    ),

    "best_parameters": search.best_params_,

    "status": status,

    "group_overlap": total_overlap,

    "final_test_used_for_optimization": False,

    "baseline_model": BASELINE_CLASSIFIER_PATH.name

}


with open(
    RESULTS_DIR / "step22_routing_config.json",
    "w"
) as file:

    json.dump(
        config,
        file,
        indent=4
    )


# =====================================================
# 17. SAVE METADATA
# =====================================================

metadata = {

    "step": 22,

    "total_samples": len(df),

    "features": list(X.columns),

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "final_test_samples": len(X_test),

    "training_groups": int(groups_train.nunique()),

    "validation_groups": int(groups_val.nunique()),

    "test_groups": int(groups_test.nunique()),

    "group_overlap": total_overlap,

    "best_cv_f1": float(search.best_score_),

    "selected_threshold": best_threshold,

    "minimum_recall_target": MINIMUM_RECALL,

    "selection_status": status,

    "final_test_used_for_optimization": False

}


with open(
    RESULTS_DIR / "step22_classifier_metadata.json",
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

print("\n========== STEP 22 OUTPUT VERIFICATION ==========")

output_files = [

    "step22_threshold_results.csv",

    "step22_classifier_comparison.csv",

    "step22_routing_classifier_candidate.pkl",

    "step22_routing_config.json",

    "step22_classifier_metadata.json"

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
# 19. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 60)

print("STEP 22 - FINAL SUMMARY")

print("=" * 60)

print("Total Samples:", len(df))

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Final Test Samples:", len(X_test))

print("Group Overlap:", total_overlap)

print("Best Group CV F1:", search.best_score_)

print("Selected Probability Threshold:", best_threshold)

print("Validation Recall:", best_row["Recall"])

print("Validation F1:", best_row["F1"])

print("Selection Status:", status)

print("\nBASELINE VS OPTIMIZED:")

print(
    comparison.to_string(index=False)
)

print("\nOriginal Champion Model Preserved: YES")

print("Final Test Used for Optimization: NO")

print("\nSTEP 22 COMPLETED SUCCESSFULLY")

print("=" * 60)