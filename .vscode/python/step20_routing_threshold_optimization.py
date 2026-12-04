import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

GENERAL_MODEL_PATH = (
    BASE_DIR / "results" / "best_extra_trees_model.pkl"
)

SPECIALIZED_MODEL_PATH = (
    BASE_DIR / "results" / "step19_best_specialized_candidate.pkl"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

THRESHOLD = 3.0

PROBABILITY_THRESHOLDS = [
    0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60
]

MINIMUM_HIGH_GAP_RECALL = 0.80


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

y_class = (y >= THRESHOLD).astype(int)

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

y_temp_class = (y_temp >= THRESHOLD).astype(int)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_class
)

y_train_class = (y_train >= THRESHOLD).astype(int)
y_val_class = (y_val >= THRESHOLD).astype(int)

print("\n========== DATA DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))

print("High Gap Training:", y_train_class.sum())
print("High Gap Validation:", y_val_class.sum())


print("\nTraining Routing Classifier...")

classifier = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesClassifier(
        n_estimators=300,
        max_features=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))

])

classifier.fit(X_train, y_train_class)

print("Routing Classifier Trained!")


print("\nLoading model configurations...")

saved_general = joblib.load(GENERAL_MODEL_PATH)
saved_specialized = joblib.load(SPECIALIZED_MODEL_PATH)

general_model = clone(saved_general)
specialized_model = clone(saved_specialized)

print("\nTraining General Extra Trees...")

general_model.fit(X_train, y_train)

high_train_mask = y_train >= THRESHOLD

X_high_train = X_train.loc[high_train_mask]
y_high_train = y_train.loc[high_train_mask]

print("High Gap Training Samples:", len(X_high_train))

print("\nTraining Specialized Extra Trees...")

specialized_model.fit(
    X_high_train,
    y_high_train
)


print("\nGenerating Validation Predictions...")

general_predictions = general_model.predict(X_val)

high_gap_predictions = specialized_model.predict(X_val)

high_gap_probabilities = classifier.predict_proba(X_val)[:, 1]

actual = y_val.to_numpy()

actual_high_mask = actual >= THRESHOLD


def evaluate_regression(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


print("\n========== THRESHOLD OPTIMIZATION ==========")

threshold_results = []

for probability_threshold in PROBABILITY_THRESHOLDS:

    route_predictions = (
        high_gap_probabilities >= probability_threshold
    ).astype(int)

    routed_predictions = general_predictions.copy()

    high_mask = route_predictions == 1

    routed_predictions[high_mask] = (
        high_gap_predictions[high_mask]
    )

    precision = precision_score(
        y_val_class,
        route_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val_class,
        route_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val_class,
        route_predictions,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val_class,
        route_predictions
    )

    mae, rmse, r2 = evaluate_regression(
        actual,
        routed_predictions
    )

    if actual_high_mask.sum() > 0:

        high_mae = mean_absolute_error(
            actual[actual_high_mask],
            routed_predictions[actual_high_mask]
        )

    else:
        high_mae = np.nan

    threshold_results.append({

        "Probability Threshold": probability_threshold,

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
    RESULTS_DIR / "step21_threshold_comparison.csv",
    index=False
)


eligible = threshold_df[
    threshold_df["Recall"] >= MINIMUM_HIGH_GAP_RECALL
]

if not eligible.empty:

    best_row = eligible.sort_values(
        by=["Overall MAE", "Overall RMSE"],
        ascending=True
    ).iloc[0]

    selection_status = (
        "Selected: Lowest validation MAE among thresholds "
        "with recall >= 0.80"
    )

else:

    best_row = threshold_df.sort_values(
        by=["F1 Score", "Overall MAE"],
        ascending=[False, True]
    ).iloc[0]

    selection_status = (
        "No threshold achieved recall >= 0.80. "
        "Selected best F1 as a provisional candidate."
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
print(selection_status)


joblib.dump(
    classifier,
    RESULTS_DIR / "step21_routing_classifier_candidate.pkl"
)

joblib.dump(
    general_model,
    RESULTS_DIR / "step21_general_model_candidate.pkl"
)

joblib.dump(
    specialized_model,
    RESULTS_DIR / "step21_specialized_model_candidate.pkl"
)

threshold_config = {

    "band_gap_threshold_eV": THRESHOLD,

    "probability_threshold": best_threshold,

    "minimum_high_gap_recall": MINIMUM_HIGH_GAP_RECALL,

    "selection_status": selection_status

}

with open(
    RESULTS_DIR / "step21_routing_config.json",
    "w"
) as file:

    json.dump(
        threshold_config,
        file,
        indent=4
    )


print("\n====================================")
print("STEP 21 COMPLETED SUCCESSFULLY")
print("====================================")

print("Threshold comparison saved.")
print("Candidate models saved.")
print("Final test data was NOT used for threshold selection.")