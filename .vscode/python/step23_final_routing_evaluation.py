import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.model_selection import train_test_split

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


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

ORIGINAL_CLASSIFIER_PATH = (
    RESULTS_DIR / "step21_routing_classifier_candidate.pkl"
)

OPTIMIZED_CLASSIFIER_PATH = (
    RESULTS_DIR / "step23_routing_classifier_candidate.pkl"
)

GENERAL_MODEL_PATH = (
    RESULTS_DIR / "step21_general_model_candidate.pkl"
)

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "step21_specialized_model_candidate.pkl"
)

CONFIG_PATH = RESULTS_DIR / "step23_routing_config.json"

BAND_GAP_THRESHOLD = 3.0


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

y_class = (y >= BAND_GAP_THRESHOLD).astype(int)

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(X))


X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y_class,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

X_val, X_test, y_val, y_test_class = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

y_test = y.loc[X_test.index]

print("\n========== FINAL TEST DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))
print("Low Gap Test:", (y_test_class == 0).sum())
print("High Gap Test:", (y_test_class == 1).sum())


print("\nLoading saved models...")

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

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

optimized_threshold = float(
    config["probability_threshold"]
)

original_threshold = 0.40

print("Original Threshold:", original_threshold)
print("Optimized Threshold:", optimized_threshold)

print("All models loaded successfully!")


print("\nGenerating test predictions...")

original_probabilities = (
    original_classifier.predict_proba(X_test)[:, 1]
)

optimized_probabilities = (
    optimized_classifier.predict_proba(X_test)[:, 1]
)

general_predictions = general_model.predict(X_test)

specialized_predictions = specialized_model.predict(X_test)


original_routes = (
    original_probabilities >= original_threshold
)

optimized_routes = (
    optimized_probabilities >= optimized_threshold
)

original_predictions = general_predictions.copy()

original_predictions[original_routes] = (
    specialized_predictions[original_routes]
)

optimized_predictions = general_predictions.copy()

optimized_predictions[optimized_routes] = (
    specialized_predictions[optimized_routes]
)


def classification_metrics(
    name,
    actual,
    predicted,
    probabilities
):

    return {
        "Classifier": name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),

        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),

        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        ),

        "Balanced Accuracy": balanced_accuracy_score(
            actual, predicted
        ),

        "ROC AUC": roc_auc_score(
            actual, probabilities
        ),

        "Specialized Samples": int(predicted.sum())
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

print(classifier_results.to_string(index=False))


def regression_metrics(name, actual, predicted):

    return {
        "Model": name,
        "Samples": len(actual),

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "R2 Score": r2_score(
            actual, predicted
        )
    }


overall_results = pd.DataFrame([

    regression_metrics(
        "General Extra Trees",
        y_test,
        general_predictions
    ),

    regression_metrics(
        "Original Routing",
        y_test,
        original_predictions
    ),

    regression_metrics(
        "Optimized Routing",
        y_test,
        optimized_predictions
    )

])

print("\n========== OVERALL REGRESSION COMPARISON ==========")

print(overall_results.to_string(index=False))


high_mask = y_test >= BAND_GAP_THRESHOLD

high_results = pd.DataFrame([

    regression_metrics(
        "General Extra Trees",
        y_test.loc[high_mask],
        general_predictions[high_mask]
    ),

    regression_metrics(
        "Original Routing",
        y_test.loc[high_mask],
        original_predictions[high_mask]
    ),

    regression_metrics(
        "Optimized Routing",
        y_test.loc[high_mask],
        optimized_predictions[high_mask]
    )

])

print("\n========== HIGH BAND GAP COMPARISON ==========")

print(high_results.to_string(index=False))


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


prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index, "composition"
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

    "Original Routed Prediction": original_predictions,

    "Optimized Routed Prediction": optimized_predictions

})

prediction_df.to_csv(
    RESULTS_DIR / "step24_final_routing_predictions.csv",
    index=False
)


classifier_results.to_csv(
    RESULTS_DIR / "step24_classifier_comparison.csv",
    index=False
)

overall_results.to_csv(
    RESULTS_DIR / "step24_overall_model_comparison.csv",
    index=False
)

high_results.to_csv(
    RESULTS_DIR / "step24_highgap_model_comparison.csv",
    index=False
)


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

confusion_df.to_csv(
    RESULTS_DIR / "step24_confusion_matrices.csv",
    index=False
)


print("\n========================================")
print("STEP 24 COMPLETED SUCCESSFULLY")
print("========================================")

print("Original and optimized routing compared.")
print("Same independent test samples used.")
print("Thresholds were not changed.")
print("Original models preserved.")
print("All results saved in results folder.")