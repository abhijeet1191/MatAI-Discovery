import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
MODEL_PATH = BASE_DIR / "results" / "step21_general_model_candidate.pkl"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


print("\n========== FILE VALIDATION ==========")

for name, path in {
    "Dataset": DATA_PATH,
    "Model": MODEL_PATH
}.items():

    print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")

    if not path.exists():
        raise FileNotFoundError(path)


print("\nLoading dataset and model...")

df = pd.read_csv(DATA_PATH)

feature_columns = df.drop(
    columns=["composition", "reduced_formula", "gap expt"]
).columns.tolist()

model = joblib.load(MODEL_PATH)

print("Dataset Samples:", len(df))
print("Input Features:", len(feature_columns))
print("Model Loaded:", type(model).__name__)


print("\n========== FEATURE COMPATIBILITY ==========")

featurizer = ElementProperty.from_preset("magpie")
featurizer.set_n_jobs(1)

feature_labels = featurizer.feature_labels()

feature_match = feature_labels == feature_columns

print("Featurizer Features:", len(feature_labels))
print("Dataset Features:", len(feature_columns))
print("Feature Names Match:", feature_match)

if not feature_match:
    raise ValueError("Feature names or order mismatch!")


def predict_material(formula):

    try:

        if not isinstance(formula, str) or not formula.strip():
            raise ValueError("Empty or invalid formula.")

        composition = Composition(formula)

        features = featurizer.featurize(composition)

        X_input = pd.DataFrame(
            [features],
            columns=feature_labels
        )

        X_input = X_input[feature_columns]

        prediction = model.predict(X_input)[0]

        if not np.isfinite(prediction):
            raise ValueError("Non-finite prediction.")

        return {
            "Formula": formula,
            "Predicted Band Gap (eV)": round(float(prediction), 4),
            "Status": "SUCCESS"
        }

    except Exception as error:

        return {
            "Formula": formula,
            "Predicted Band Gap (eV)": np.nan,
            "Status": f"FAILED: {str(error)}"
        }


print("\n========== SINGLE MATERIAL TEST ==========")

single_result = predict_material("TiO2")

print(single_result)


print("\n========== MULTIPLE MATERIAL TEST ==========")

test_formulas = [
    "Al2O3",
    "SiO2",
    "TiO2",
    "Fe2O3",
    "CaTiO3"
]

batch_results = [
    predict_material(formula)
    for formula in test_formulas
]

batch_df = pd.DataFrame(batch_results)

print(batch_df.to_string(index=False))

batch_df.to_csv(
    RESULTS_DIR / "step28_batch_predictions.csv",
    index=False
)


print("\n========== INVALID INPUT TEST ==========")

invalid_formulas = [
    "",
    "ABC123",
    "@#$%"
]

invalid_results = [
    predict_material(formula)
    for formula in invalid_formulas
]

invalid_df = pd.DataFrame(invalid_results)

print(invalid_df.to_string(index=False))

invalid_df.to_csv(
    RESULTS_DIR / "step28_invalid_input_tests.csv",
    index=False
)


successful = sum(
    result["Status"] == "SUCCESS"
    for result in batch_results
)

failed = len(batch_results) - successful

print("\n========== DEPLOYMENT READINESS SUMMARY ==========")

print("Single Prediction:", single_result["Status"])
print("Batch Predictions:", successful)
print("Batch Failures:", failed)
print("Invalid Inputs Tested:", len(invalid_results))

if single_result["Status"] == "SUCCESS" and failed == 0:
    print("\nBASIC DEPLOYMENT CHECK: PASSED")
else:
    print("\nBASIC DEPLOYMENT CHECK: NEEDS REVIEW")

print("\nSTEP 28 COMPLETED!")

print("Results saved in results folder.")