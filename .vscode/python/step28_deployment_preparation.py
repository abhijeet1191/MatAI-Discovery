import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
APP_PATH = BASE_DIR / "app" / "app.py"

RESULTS_DIR = BASE_DIR / "results"

REPORT_PATH = (
    RESULTS_DIR / "step28_deployment_audit.json"
)

MODEL_CANDIDATES = [
    RESULTS_DIR / "best_extra_trees_model.pkl",
    RESULTS_DIR / "step20_general_model_candidate.pkl"
]

REQUIREMENTS_PATH = BASE_DIR / "requirements.txt"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print("\n================================================")
print("STEP 28 - DEPLOYMENT PREPARATION")
print("================================================")


# =====================================================
# 2. REQUIRED FILE VALIDATION
# =====================================================

print("\n========== REQUIRED FILE VALIDATION ==========")

checks = {}

required_paths = {
    "Dataset": DATA_PATH,
    "Streamlit Application": APP_PATH
}

for name, path in required_paths.items():

    exists = path.is_file()

    checks[name] = exists

    print(
        f"{name}: {'FOUND' if exists else 'MISSING'}"
    )


# =====================================================
# 3. MODEL FILE VALIDATION
# =====================================================

print("\n========== MODEL FILE VALIDATION ==========")

available_models = []

for model_path in MODEL_CANDIDATES:

    if model_path.is_file():

        available_models.append(model_path)

        print(f"[FOUND] {model_path.name}")

    else:

        print(f"[MISSING] {model_path.name}")


checks["At Least One Model Available"] = (
    len(available_models) > 0
)


# =====================================================
# 4. DATASET INSPECTION
# =====================================================

print("\n========== DATASET INSPECTION ==========")

dataset_info = {}

feature_columns = []

df = None

if DATA_PATH.is_file():

    try:

        df = pd.read_csv(DATA_PATH)

        required_columns = [
            "composition",
            "reduced_formula",
            "gap expt"
        ]

        feature_columns = [
            col for col in df.columns
            if col not in required_columns
        ]

        dataset_info = {
            "samples": int(len(df)),
            "total_columns": int(len(df.columns)),
            "input_features": int(len(feature_columns)),
            "target_column_present": (
                "gap expt" in df.columns
            ),
            "composition_column_present": (
                "composition" in df.columns
            ),
            "reduced_formula_present": (
                "reduced_formula" in df.columns
            ),
            "missing_values": int(
                df.isnull().sum().sum()
            )
        }

        print("Dataset Shape:", df.shape)
        print("Samples:", len(df))
        print("Input Features:", len(feature_columns))
        print(
            "Missing Values:",
            dataset_info["missing_values"]
        )

        checks["Target Column"] = (
            dataset_info["target_column_present"]
        )

        checks["Composition Column"] = (
            dataset_info["composition_column_present"]
        )

        checks["Reduced Formula Column"] = (
            dataset_info["reduced_formula_present"]
        )

        checks["Dataset Not Empty"] = len(df) > 0

        checks["Input Features Available"] = (
            len(feature_columns) > 0
        )

    except Exception as error:

        print("Dataset Inspection Failed:", error)

        checks["Dataset Read Successfully"] = False

else:

    print("Dataset inspection skipped.")


# =====================================================
# 5. MODEL INSPECTION
# =====================================================

print("\n========== MODEL INSPECTION ==========")

model_info = []

successfully_loaded_models = 0

for model_path in available_models:

    try:

        model = joblib.load(model_path)

        expected_features = getattr(
            model,
            "n_features_in_",
            None
        )

        feature_compatibility = None

        if expected_features is not None and feature_columns:

            feature_compatibility = (
                int(expected_features) == len(feature_columns)
            )

        elif hasattr(model, "feature_names_in_"):

            model_features = list(
                model.feature_names_in_
            )

            feature_compatibility = (
                model_features == feature_columns
            )

        else:

            feature_compatibility = None


        info = {
            "model_file": model_path.name,

            "model_type": type(model).__name__,

            "expected_features": (
                int(expected_features)
                if expected_features is not None
                else None
            ),

            "dataset_features": len(feature_columns),

            "feature_compatibility": (
                bool(feature_compatibility)
                if feature_compatibility is not None
                else "NOT_AVAILABLE"
            ),

            "load_status": "SUCCESS"
        }

        model_info.append(info)

        successfully_loaded_models += 1

        print("\nModel:", model_path.name)

        print("Type:", type(model).__name__)

        print("Expected Features:", expected_features)

        print(
            "Feature Compatibility:",
            feature_compatibility
        )

        print("Loading: SUCCESS")

    except Exception as error:

        model_info.append({

            "model_file": model_path.name,

            "load_status": "FAILED",

            "error": str(error)
        })

        print("\nModel Loading Failed:", model_path.name)

        print(error)


checks["At Least One Model Loaded Successfully"] = (
    successfully_loaded_models > 0
)


# =====================================================
# 6. REQUIREMENTS FILE VALIDATION
# =====================================================

print("\n========== DEPLOYMENT FILES ==========")

requirements_exists = REQUIREMENTS_PATH.is_file()

checks["Requirements File Exists"] = requirements_exists

requirements_count = 0

requirements_nonempty = False

if requirements_exists:

    requirements_text = REQUIREMENTS_PATH.read_text(
        encoding="utf-8"
    )

    requirement_lines = [
        line.strip()
        for line in requirements_text.splitlines()
        if line.strip()
        and not line.strip().startswith("#")
    ]

    requirements_count = len(requirement_lines)

    requirements_nonempty = requirements_count > 0

    print("requirements.txt: FOUND")

    print("Dependency Entries:", requirements_count)

    print(
        "Requirements Non-Empty:",
        requirements_nonempty
    )

else:

    print("requirements.txt: MISSING")


# =====================================================
# 7. DEPLOYMENT AUDIT SUMMARY
# =====================================================

print("\n========== DEPLOYMENT AUDIT SUMMARY ==========")

passed = sum(
    bool(value)
    for value in checks.values()
)

total = len(checks)

all_checks_passed = all(checks.values())

model_feature_checks = [
    item.get("feature_compatibility")
    for item in model_info
    if item.get("load_status") == "SUCCESS"
]

feature_compatibility_review = (
    all(value is True for value in model_feature_checks)
    if model_feature_checks
    and all(value != "NOT_AVAILABLE" for value in model_feature_checks)
    else None
)

deployment_ready = (
    all_checks_passed
    and successfully_loaded_models > 0
    and requirements_nonempty
    and feature_compatibility_review is True
)

deployment_status = (
    "READY_FOR_NEXT_REVIEW"
    if deployment_ready
    else "REVIEW_REQUIRED"
)


# =====================================================
# 8. GENERATE JSON REPORT
# =====================================================

report = {

    "step": 28,

    "step_name": "Deployment Preparation",

    "checks": checks,

    "passed_checks": int(passed),

    "total_checks": int(total),

    "dataset_information": dataset_info,

    "available_models": model_info,

    "successfully_loaded_models": (
        successfully_loaded_models
    ),

    "requirements_information": {

        "file_exists": requirements_exists,

        "dependency_entries": requirements_count,

        "non_empty": requirements_nonempty
    },

    "model_feature_compatibility": (
        feature_compatibility_review
    ),

    "deployment_status": deployment_status
}


with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n========== FINAL SUMMARY ==========")

print(f"Passed Checks: {passed}/{total}")

print(
    "Successfully Loaded Models:",
    successfully_loaded_models
)

print(
    "Requirements Entries:",
    requirements_count
)

print(
    "Model Feature Compatibility:",
    feature_compatibility_review
)

print("Deployment Status:", deployment_status)

print("\nReport Saved:")

print(REPORT_PATH)

print("\nOriginal Champion Model Modified: NO")

print("Streamlit Application Modified: NO")

print("\n================================================")

print("STEP 28 COMPLETED")

print("================================================")