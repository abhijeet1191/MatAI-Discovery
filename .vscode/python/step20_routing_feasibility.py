import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.base import clone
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


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


y_train_class = (
    y_train >= THRESHOLD
).astype(int)

y_test_class = (
    y_test >= THRESHOLD
).astype(int)

print("\n========== CLASS DISTRIBUTION ==========")

print("Low Gap Training:", (y_train_class == 0).sum())
print("High Gap Training:", (y_train_class == 1).sum())

print("Low Gap Testing:", (y_test_class == 0).sum())
print("High Gap Testing:", (y_test_class == 1).sum())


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

print("Classifier Training Completed!")


print("\n========== ROUTING CLASSIFIER RESULTS ==========")

route_predictions = classifier.predict(X_test)

route_probabilities = classifier.predict_proba(X_test)[:, 1]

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
    route_probabilities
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


print("\nLoading regression models...")

general_model = joblib.load(
    GENERAL_MODEL_PATH
)

specialized_model = joblib.load(
    SPECIALIZED_MODEL_PATH
)


print("\nGenerating General Model Predictions...")

general_predictions = general_model.predict(X_test)


print("\nApplying Automatic Routing...")

routed_predictions = general_predictions.copy()

high_mask = route_predictions == 1

print("Samples routed to General Model:",
      (~high_mask).sum())

print("Samples routed to Specialized Model:",
      high_mask.sum())

if high_mask.sum() > 0:

    specialized_predictions = specialized_model.predict(
        X_test.loc[high_mask]
    )

    routed_predictions[high_mask] = specialized_predictions


def evaluate(name, actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(
        actual, predicted
    )

    return {

        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2

    }

print("\n========== ROUTING PERFORMANCE ==========")

results = []

results.append(
    evaluate(
        "General Extra Trees",
        y_test,
        general_predictions
    )
)

results.append(
    evaluate(
        "Automatic Routing",
        y_test,
        routed_predictions
    )
)

comparison_df = pd.DataFrame(results)

print(comparison_df.to_string(index=False))


print("\n========== HIGH BAND GAP PERFORMANCE ==========")

actual_high_mask = y_test >= THRESHOLD

if actual_high_mask.sum() > 0:

    high_results = []

    high_results.append(
        evaluate(
            "General Extra Trees",
            y_test.loc[actual_high_mask],
            general_predictions[actual_high_mask]
        )
    )

    high_results.append(
        evaluate(
            "Automatic Routing",
            y_test.loc[actual_high_mask],
            routed_predictions[actual_high_mask]
        )
    )

    high_df = pd.DataFrame(high_results)

    print(high_df.to_string(index=False))

    high_df.to_csv(
        RESULTS_DIR / "step20_highgap_routing_results.csv",
        index=False
    )


prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_test.index, "composition"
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

prediction_df.to_csv(
    RESULTS_DIR / "step20_routing_predictions.csv",
    index=False
)


classifier_results = pd.DataFrame([{

    "Accuracy": accuracy,

    "Precision": precision,

    "Recall": recall,

    "F1 Score": f1,

    "Balanced Accuracy": balanced_acc,

    "ROC AUC": auc

}])

classifier_results.to_csv(
    RESULTS_DIR / "step20_routing_classifier_metrics.csv",
    index=False
)

comparison_df.to_csv(
    RESULTS_DIR / "step20_routing_comparison.csv",
    index=False
)

joblib.dump(
    classifier,
    RESULTS_DIR / "routing_classifier_candidate.pkl"
)

print("\n====================================")
print("STEP 20 COMPLETED SUCCESSFULLY")
print("====================================")

print("Routing classifier saved.")
print("Regression models preserved.")
print("All results saved in results folder.")