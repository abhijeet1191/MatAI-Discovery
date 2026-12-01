import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = (
    RESULTS_DIR / "step21_general_model_candidate.pkl"
)

REPORT_PATH = (
    RESULTS_DIR / "step25_final_model_audit.json"
)


print("\n========== FILE VALIDATION ==========")

required_files = {
    "Dataset": DATA_PATH,
    "General Extra Trees Model": MODEL_PATH
}

for name, path in required_files.items():

    exists = path.exists()

    print(f"{name}: {'FOUND' if exists else 'MISSING'}")

    if not exists:
        raise FileNotFoundError(
            f"{name} not found: {path}"
        )


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "composition",
    "reduced_formula",
    "gap expt"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

X = df.drop(
    columns=[
        "composition",
        "reduced_formula",
        "gap expt"
    ]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(X))


y_class = (y >= 3.0).astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

y_temp_class = (y_temp >= 3.0).astype(int)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_class
)

print("\n========== DATA DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Test Samples:", len(X_test))


print("\nLoading General Extra Trees...")

model = joblib.load(MODEL_PATH)

print("Model Loaded Successfully!")


print("\n========== FEATURE COMPATIBILITY ==========")

expected_features = getattr(
    model,
    "n_features_in_",
    None
)

if expected_features is None:
    print("Model does not expose n_features_in_")
else:
    print("Model Expected Features:", expected_features)
    print("Dataset Features:", X.shape[1])

    if expected_features != X.shape[1]:
        raise ValueError(
            "Feature count mismatch!"
        )

feature_names = getattr(
    model,
    "feature_names_in_",
    None
)

if feature_names is not None:

    feature_match = list(feature_names) == list(X.columns)

    print("Feature Names Match:", feature_match)

    if not feature_match:
        raise ValueError(
            "Feature names/order mismatch!"
        )

else:
    print("Feature name metadata not available.")


print("\n========== PREDICTION CONSISTENCY ==========")

sample = X_test.iloc[:10]

prediction_1 = model.predict(sample)
prediction_2 = model.predict(sample)

consistent = np.allclose(
    prediction_1,
    prediction_2
)

print("Repeated Predictions Match:", consistent)

if not consistent:
    raise ValueError(
        "Prediction consistency check failed!"
    )


print("\n========== FINAL MODEL PERFORMANCE ==========")

predictions = model.predict(X_test)

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(
    y_test,
    predictions
)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


print("\n========== MODEL INFORMATION ==========")

print("Model Type:", type(model).__name__)
print("Model File:", MODEL_PATH.name)


report = {

    "model_name": "General Extra Trees",

    "model_file": MODEL_PATH.name,

    "dataset_samples": int(len(df)),

    "input_features": int(X.shape[1]),

    "training_samples": int(len(X_train)),

    "validation_samples": int(len(X_val)),

    "test_samples": int(len(X_test)),

    "feature_count_match": (
        expected_features == X.shape[1]
        if expected_features is not None
        else None
    ),

    "prediction_consistency": bool(consistent),

    "test_mae": float(mae),

    "test_rmse": float(rmse),

    "test_r2": float(r2),

    "audit_status": "COMPLETED"

}

with open(REPORT_PATH, "w") as file:
    json.dump(report, file, indent=4)

print("\n====================================")
print("STEP 25 COMPLETED SUCCESSFULLY")
print("====================================")

print("Audit report saved:")
print(REPORT_PATH)

print("\nNo existing model was modified.")