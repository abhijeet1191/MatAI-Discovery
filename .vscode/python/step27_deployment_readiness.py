import joblib
import json
import numpy as np
import pandas as pd

from pathlib import Path
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

MODEL_PATH = (
    BASE_DIR / "results" /
    "step20_general_model_candidate.pkl"
)

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print("\n================================================")
print("STEP 27 - DEPLOYMENT READINESS")
print("================================================")


# =====================================================
# 2. FILE VALIDATION
# =====================================================

print("\n========== FILE VALIDATION ==========")

for name, path in {
    "Dataset": DATA_PATH,
    "Model": MODEL_PATH
}.items():

    print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")

    if not path.exists():
        raise FileNotFoundError(path)


# =====================================================
# 3. LOAD DATASET AND MODEL
# =====================================================

print("\n========== LOADING DATASET AND MODEL ==========")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "composition",
    "reduced_formula",
    "gap expt"
]

for column in required_columns:

    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )


feature_columns = df.drop(
    columns=required_columns
).columns.tolist()

model = joblib.load(MODEL_PATH)

print("Dataset Samples:", len(df))
print("Input Features:", len(feature_columns))
print("Model Loaded:", type(model).__name__)


# =====================================================
# 4. FEATURE COMPATIBILITY
# =====================================================

print("\n========== FEATURE COMPATIBILITY ==========")

featurizer = ElementProperty.from_preset("magpie")

featurizer.set_n_jobs(1)

feature_labels = featurizer.feature_labels()

feature_match = (
    feature_labels == feature_columns
)

print("Featurizer Features:", len(feature_labels))
print("Dataset Features:", len(feature_columns))
print("Feature Names Match:", feature_match)

if not feature_match:

    raise ValueError(
        "Feature names or order mismatch!"
    )


# Check model input feature compatibility

model_feature_match = True

if hasattr(model, "feature_names_in_"):

    model_features = list(model.feature_names_in_)

    model_feature_match = (
        model_features == feature_columns
    )

    print(
        "Model Feature Names Match:",
        model_feature_match
    )

    if not model_feature_match:

        raise ValueError(
            "Model feature names or order mismatch!"
        )

else:

    print(
        "Model Feature Names: Not directly available"
    )


# =====================================================
# 5. MATERIAL PREDICTION FUNCTION
# =====================================================

def predict_material(formula):

    try:

        if not isinstance(formula, str) or not formula.strip():

            raise ValueError(
                "Empty or invalid chemical formula."
            )

        composition = Composition(formula)

        if composition.num_atoms <= 0:

            raise ValueError(
                "Invalid chemical composition."
            )

        features = featurizer.featurize(composition)

        if not np.isfinite(features).all():

            raise ValueError(
                "Generated features contain non-finite values."
            )

        X_input = pd.DataFrame(
            [features],
            columns=feature_labels
        )

        X_input = X_input[feature_columns]

        prediction = model.predict(X_input)[0]

        if not np.isfinite(prediction):

            raise ValueError(
                "Non-finite prediction."
            )

        return {
            "Formula": formula,
            "Predicted Band Gap (eV)": round(
                float(prediction), 4
            ),
            "Status": "SUCCESS"
        }

    except Exception as error:

        return {
            "Formula": formula,
            "Predicted Band Gap (eV)": np.nan,
            "Status": f"FAILED: {str(error)}"
        }


# =====================================================
# 6. SINGLE MATERIAL TEST
# =====================================================

print("\n========== SINGLE MATERIAL TEST ==========")

single_result = predict_material("TiO2")

print(single_result)


# =====================================================
# 7. MULTIPLE MATERIAL TEST
# =====================================================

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
    RESULTS_DIR / "step27_batch_predictions.csv",
    index=False
)


# =====================================================
# 8. INVALID INPUT TEST
# =====================================================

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
    RESULTS_DIR / "step27_invalid_input_tests.csv",
    index=False
)


# =====================================================
# 9. DEPLOYMENT READINESS SUMMARY
# =====================================================

successful = sum(
    result["Status"] == "SUCCESS"
    for result in batch_results
)

failed = len(batch_results) - successful

invalid_rejected = sum(
    result["Status"].startswith("FAILED")
    for result in invalid_results
)

single_success = (
    single_result["Status"] == "SUCCESS"
)

feature_validation = (
    feature_match and model_feature_match
)

deployment_passed = (
    single_success
    and successful == len(test_formulas)
    and failed == 0
    and invalid_rejected == len(invalid_formulas)
    and feature_validation
)


print("\n========== DEPLOYMENT READINESS SUMMARY ==========")

print("Single Prediction:", single_result["Status"])

print("Batch Predictions Successful:", successful)

print("Batch Prediction Failures:", failed)

print("Invalid Inputs Tested:", len(invalid_results))

print("Invalid Inputs Rejected:", invalid_rejected)

print("Feature Compatibility:", feature_validation)


# =====================================================
# 10. SAVE AUDIT REPORT
# =====================================================

audit_report = {

    "step": 27,

    "step_name": "Deployment Readiness",

    "dataset_samples": len(df),

    "input_features": len(feature_columns),

    "model_path": str(MODEL_PATH),

    "feature_names_match": bool(feature_match),

    "model_feature_match": bool(model_feature_match),

    "single_prediction_status": single_result["Status"],

    "batch_successful": successful,

    "batch_failed": failed,

    "invalid_inputs_tested": len(invalid_results),

    "invalid_inputs_rejected": invalid_rejected,

    "deployment_readiness": (
        "PASSED" if deployment_passed else "NEEDS REVIEW"
    )
}


audit_path = (
    RESULTS_DIR / "step27_deployment_readiness_audit.json"
)

with open(audit_path, "w", encoding="utf-8") as file:

    json.dump(
        audit_report,
        file,
        indent=4
    )


# =====================================================
# 11. FINAL SUMMARY
# =====================================================

print("\n========== FINAL SUMMARY ==========")

print(
    "Deployment Readiness:",
    "PASSED" if deployment_passed else "NEEDS REVIEW"
)

print("\n========== OUTPUT FILES ==========")

print("1. step27_batch_predictions.csv")

print("2. step27_invalid_input_tests.csv")

print("3. step27_deployment_readiness_audit.json")


print("\n================================================")

if deployment_passed:

    print("STEP 27 COMPLETED SUCCESSFULLY")

else:

    print("STEP 27 COMPLETED - REVIEW REQUIRED")

print("================================================")