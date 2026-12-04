import json
import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
APP_PATH = BASE_DIR / "app" / "app.py"
RESULTS_DIR = BASE_DIR / "results"

REPORT_PATH = RESULTS_DIR / "step29_deployment_audit.json"

MODEL_CANDIDATES = [
    RESULTS_DIR / "best_extra_trees_model.pkl",
    RESULTS_DIR / "step21_general_model_candidate.pkl",
]


print("\n========== STEP 29: DEPLOYMENT PREPARATION ==========")

checks = {}

required_paths = {
    "Dataset": DATA_PATH,
    "Streamlit Application": APP_PATH,
}

for name, path in required_paths.items():

    exists = path.exists()

    checks[name] = exists

    print(f"{name}: {'FOUND' if exists else 'MISSING'}")


print("\n========== MODEL FILE VALIDATION ==========")

available_models = []

for model_path in MODEL_CANDIDATES:

    if model_path.exists():

        available_models.append(model_path)

        print(f"FOUND: {model_path.name}")

    else:

        print(f"MISSING: {model_path.name}")


checks["At least One Model Available"] = len(available_models) > 0


dataset_info = {}

if DATA_PATH.exists():

    print("\n========== DATASET INSPECTION ==========")

    df = pd.read_csv(DATA_PATH)

    feature_columns = [
        col for col in df.columns
        if col not in [
            "composition",
            "reduced_formula",
            "gap expt"
        ]
    ]

    dataset_info = {
        "samples": int(len(df)),
        "total_columns": int(len(df.columns)),
        "input_features": int(len(feature_columns)),
        "target_column_present": "gap expt" in df.columns,
        "composition_column_present": "composition" in df.columns,
        "reduced_formula_present": "reduced_formula" in df.columns,
    }

    print("Dataset Shape:", df.shape)
    print("Samples:", len(df))
    print("Input Features:", len(feature_columns))

    checks["Target Column"] = dataset_info["target_column_present"]
    checks["Composition Column"] = dataset_info["composition_column_present"]
    checks["Reduced Formula Column"] = dataset_info["reduced_formula_present"]


model_info = []

print("\n========== MODEL INSPECTION ==========")

for model_path in available_models:

    try:

        model = joblib.load(model_path)

        expected_features = getattr(
            model,
            "n_features_in_",
            None
        )

        info = {
            "model_file": model_path.name,
            "model_type": type(model).__name__,
            "expected_features": (
                int(expected_features)
                if expected_features is not None
                else None
            ),
            "load_status": "SUCCESS"
        }

        model_info.append(info)

        print("\nModel:", model_path.name)
        print("Type:", type(model).__name__)
        print("Expected Features:", expected_features)
        print("Loading: SUCCESS")

    except Exception as error:

        model_info.append({
            "model_file": model_path.name,
            "load_status": "FAILED",
            "error": str(error)
        })

        print("Model Loading Failed:", model_path.name)
        print(error)


print("\n========== DEPLOYMENT FILES ==========")

requirements_path = BASE_DIR / "requirements.txt"

checks["Requirements File"] = requirements_path.exists()

print(
    "requirements.txt:",
    "FOUND" if requirements_path.exists() else "MISSING"
)


passed = sum(checks.values())
total = len(checks)

report = {
    "step": 29,
    "step_name": "Deployment Preparation",
    "checks": checks,
    "passed_checks": int(passed),
    "total_checks": int(total),
    "dataset_information": dataset_info,
    "available_models": model_info,
    "deployment_status": (
        "READY_FOR_NEXT_REVIEW"
        if all(checks.values()) and model_info
        else "REVIEW_REQUIRED"
    )
}


RESULTS_DIR.mkdir(exist_ok=True)

with open(REPORT_PATH, "w") as file:

    json.dump(report, file, indent=4)


print("\n========== DEPLOYMENT READINESS SUMMARY ==========")

print(f"Passed Checks: {passed}/{total}")

print("Deployment Status:", report["deployment_status"])

print("\nReport Saved:")
print(REPORT_PATH)

print("\nSTEP 29 COMPLETED!")
print("No existing model or application file was modified.")