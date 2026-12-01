import joblib
import numpy as np
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

MODEL_PATHS = {
    "Original Extra Trees": RESULTS_DIR / "best_extra_trees_model.pkl",
    "Step 21 General Model": RESULTS_DIR / "step21_general_model_candidate.pkl"
}

OUTPUT_PATH = RESULTS_DIR / "step26_model_comparison.csv"


print("\n========== FILE VALIDATION ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

for name, path in MODEL_PATHS.items():
    print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")

    if not path.exists():
        raise FileNotFoundError(path)


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["composition", "reduced_formula", "gap expt"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(X))

sample = X.iloc[:20].copy()


print("\n========== MODEL INSPECTION ==========")

models = {}
predictions = {}

comparison_rows = []

for name, path in MODEL_PATHS.items():

    print(f"\nInspecting: {name}")

    model = joblib.load(path)
    models[name] = model

    print("Model Type:", type(model).__name__)

    expected_features = getattr(
        model,
        "n_features_in_",
        None
    )

    print("Expected Features:", expected_features)
    print("Dataset Features:", X.shape[1])

    feature_names = getattr(
        model,
        "feature_names_in_",
        None
    )

    if feature_names is not None:

        feature_match = (
            list(feature_names) == list(X.columns)
        )

        print("Feature Names Match:", feature_match)

    else:
        feature_match = None
        print("Feature Names Metadata: Not Available")

    if (
        expected_features is not None
        and expected_features != X.shape[1]
    ):
        print("STATUS: FEATURE COUNT MISMATCH")
        continue

    if feature_match is False:
        print("STATUS: FEATURE ORDER MISMATCH")
        continue

    try:

        pred = model.predict(sample)

        predictions[name] = pred

        print("Prediction Successful:", True)
        print("First 5 Predictions:", pred[:5])

        comparison_rows.append({
            "Model": name,
            "Model File": path.name,
            "Model Type": type(model).__name__,
            "Expected Features": expected_features,
            "Dataset Features": X.shape[1],
            "Feature Names Match": feature_match,
            "Prediction Successful": True,
            "Mean Prediction": float(np.mean(pred)),
            "Minimum Prediction": float(np.min(pred)),
            "Maximum Prediction": float(np.max(pred))
        })

    except Exception as error:

        print("Prediction Failed:", error)


print("\n========== PREDICTION COMPARISON ==========")

if len(predictions) == 2:

    model_names = list(predictions.keys())

    pred_a = predictions[model_names[0]]
    pred_b = predictions[model_names[1]]

    difference = np.abs(pred_a - pred_b)

    print("Mean Absolute Prediction Difference:",
          np.mean(difference))

    print("Maximum Prediction Difference:",
          np.max(difference))

    print("Predictions Identical:",
          np.allclose(pred_a, pred_b))

    comparison_df = pd.DataFrame({
        "Composition": df.iloc[:20]["composition"].values,
        "Actual Band Gap": y.iloc[:20].values,
        "Original Extra Trees": pred_a,
        "Step 21 General Model": pred_b,
        "Absolute Difference": difference
    })

    comparison_df.to_csv(
        RESULTS_DIR / "step26_prediction_comparison.csv",
        index=False
    )

    print("\nPrediction comparison saved.")

else:
    print("Both models could not be compared.")


if comparison_rows:

    audit_df = pd.DataFrame(comparison_rows)

    audit_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nModel audit saved:", OUTPUT_PATH)

else:

    print("\nNo compatible models found.")


print("\n====================================")
print("STEP 26 COMPLETED")
print("====================================")

print("Note:")
print("Prediction comparison uses the same 20 samples.")
print("It does not establish which model generalizes better.")
print("No existing model was modified.")