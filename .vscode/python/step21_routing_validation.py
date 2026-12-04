import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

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


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

CLASSIFIER_PATH = (
    RESULTS_DIR / "step21_routing_classifier_candidate.pkl"
)

GENERAL_MODEL_PATH = (
    RESULTS_DIR / "step21_general_model_candidate.pkl"
)

SPECIALIZED_MODEL_PATH = (
    RESULTS_DIR / "step21_specialized_model_candidate.pkl"
)

CONFIG_PATH = RESULTS_DIR / "step21_routing_config.json"

BAND_GAP_THRESHOLD = 3.0



print("\nLoading dataset and saved models...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

import json

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

PROBABILITY_THRESHOLD = config["probability_threshold"]

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Selected Probability Threshold:", PROBABILITY_THRESHOLD)


y_class = (y >= BAND_GAP_THRESHOLD).astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

y_temp_class = (y_temp >= BAND_GAP_THRESHOLD).astype(int)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_class
)

y_test_class = (
    y_test >= BAND_GAP_THRESHOLD
).astype(int)

print("\n========== FINAL TEST DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Final Test Samples:", len(X_test))

print("Low Gap Test Samples:", (y_test_class == 0).sum())
print("High Gap Test Samples:", (y_test_class == 1).sum())


print("\nLoading saved candidate models...")

classifier = joblib.load(CLASSIFIER_PATH)

general_model = joblib.load(GENERAL_MODEL_PATH)

specialized_model = joblib.load(SPECIALIZED_MODEL_PATH)

print("All models loaded successfully!")


print("\nGenerating final test predictions...")

general_predictions = general_model.predict(X_test)

specialized_predictions = specialized_model.predict(X_test)

high_gap_probabilities = classifier.predict_proba(X_test)[:, 1]


route_predictions = (
    high_gap_probabilities >= PROBABILITY_THRESHOLD
).astype(int)

routed_predictions = general_predictions.copy()

high_mask = route_predictions == 1

routed_predictions[high_mask] = (
    specialized_predictions[high_mask]
)

print("\n========== ROUTING DISTRIBUTION ==========")

print("General Model Samples:", (~high_mask).sum())
print("Specialized Model Samples:", high_mask.sum())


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

auc = roc_auc_score(
    y_test_class,
    high_gap_probabilities
)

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


def evaluate_model(name, actual, predicted):

    return {
        "Model": name,
        "Samples": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2 Score": r2_score(actual, predicted)
    }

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

print(overall_results.to_string(index=False))


print("\n========== HIGH BAND GAP PERFORMANCE ==========")

actual_high_mask = y_test >= BAND_GAP_THRESHOLD

high_results = pd.DataFrame([

    evaluate_model(
        "General Extra Trees",
        y_test.loc[actual_high_mask],
        general_predictions[actual_high_mask]
    ),

    evaluate_model(
        "Automatic Routing",
        y_test.loc[actual_high_mask],
        routed_predictions[actual_high_mask]
    )

])

print(high_results.to_string(index=False))


print("\n========== ROUTING ERROR ANALYSIS ==========")

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)


prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index, "composition"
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

prediction_df.to_csv(
    RESULTS_DIR / "step22_routing_test_predictions.csv",
    index=False
)


classifier_results = pd.DataFrame([{

    "Probability Threshold": PROBABILITY_THRESHOLD,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Balanced Accuracy": balanced_acc,
    "ROC AUC": auc

}])

classifier_results.to_csv(
    RESULTS_DIR / "step22_classifier_test_metrics.csv",
    index=False
)

overall_results.to_csv(
    RESULTS_DIR / "step22_overall_regression_results.csv",
    index=False
)

high_results.to_csv(
    RESULTS_DIR / "step22_highgap_regression_results.csv",
    index=False
)


print("\n====================================")
print("STEP 22 COMPLETED SUCCESSFULLY")
print("====================================")

print("Final test evaluation completed.")
print("Threshold was not changed.")
print("No model was retrained.")
print("All results saved in results folder.")