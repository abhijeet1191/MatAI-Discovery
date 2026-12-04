import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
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


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

BAND_GAP_THRESHOLD = 3.0

MINIMUM_RECALL = 0.80

PROBABILITY_THRESHOLDS = np.arange(
    0.15, 0.651, 0.025
)


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

y_class = (
    y >= BAND_GAP_THRESHOLD
).astype(int)

print("Dataset Shape:", df.shape)
print("Features:", X.shape[1])
print("Total Samples:", len(X))


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_class,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA DISTRIBUTION ==========")

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

print("High Gap Training:", y_train.sum())
print("High Gap Validation:", y_val.sum())
print("High Gap Test:", y_test.sum())


pipeline = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesClassifier(
        random_state=42,
        n_jobs=1
    ))

])


param_distributions = {

    "model__n_estimators": [200, 300, 500],

    "model__max_depth": [None, 10, 20, 30],

    "model__min_samples_split": randint(2, 15),

    "model__min_samples_leaf": randint(1, 8),

    "model__max_features": ["sqrt", 0.7, 1.0],

    "model__class_weight": [
        "balanced",
        "balanced_subsample",
        None
    ]

}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=param_distributions,

    n_iter=25,

    scoring="f1",

    cv=cv,

    random_state=42,

    n_jobs=-1,

    verbose=1

)

print("\nStarting Routing Classifier Optimization...")

search.fit(X_train, y_train)

best_classifier = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest CV F1:")
print(search.best_score_)


print("\nGenerating Validation Probabilities...")

val_probabilities = best_classifier.predict_proba(
    X_val
)[:, 1]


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

        "Threshold": threshold,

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

threshold_df = pd.DataFrame(threshold_results)

print(threshold_df.to_string(index=False))

threshold_df.to_csv(
    RESULTS_DIR / "step23_threshold_results.csv",
    index=False
)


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

    status = "Recall target not achieved"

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


baseline_classifier = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesClassifier(
        n_estimators=300,
        max_features=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))

])

baseline_classifier.fit(X_train, y_train)

baseline_probabilities = (
    baseline_classifier.predict_proba(X_val)[:, 1]
)

baseline_predictions = (
    baseline_probabilities >= 0.50
).astype(int)

optimized_predictions = (
    val_probabilities >= best_threshold
).astype(int)

comparison = pd.DataFrame([

    {
        "Model": "Baseline Classifier",
        "Threshold": 0.50,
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

print(comparison.to_string(index=False))

comparison.to_csv(
    RESULTS_DIR / "step23_classifier_comparison.csv",
    index=False
)


joblib.dump(
    best_classifier,
    RESULTS_DIR / "step23_routing_classifier_candidate.pkl"
)

config = {

    "band_gap_threshold_eV": BAND_GAP_THRESHOLD,

    "probability_threshold": best_threshold,

    "minimum_recall_target": MINIMUM_RECALL,

    "validation_recall": float(best_row["Recall"]),

    "validation_precision": float(best_row["Precision"]),

    "validation_f1": float(best_row["F1"]),

    "status": status

}

with open(
    RESULTS_DIR / "step23_routing_config.json",
    "w"
) as file:

    json.dump(config, file, indent=4)


print("\n====================================")
print("STEP 23 COMPLETED SUCCESSFULLY")
print("====================================")

print("Optimized classifier saved.")
print("Selected threshold:", best_threshold)
print("Original models preserved.")
print("Final test set was not used for optimization.")
print("Results saved in results folder.")