import json
import joblib
import warnings
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = RESULTS_DIR / "best_model.pkl"

METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

PREDICTION_PATH = RESULTS_DIR / "step7_material_predictions.csv"

TARGET_COLUMN = "gap expt"

GROUP_COLUMN = "reduced_formula"


print("\n" + "=" * 55)

print("MAT AI DISCOVERY - MATERIAL PREDICTION")

print("=" * 55)


print("\nChecking Required Files...")

required_paths = [
    DATA_PATH,
    MODEL_PATH,
    METADATA_PATH
]

for path in required_paths:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print("[OK]", path.name)


print("\nLoading Step4 Champion Model...")

model = joblib.load(MODEL_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)

feature_columns = metadata.get("feature_columns")

if not feature_columns:

    raise ValueError(
        "Feature columns missing from Step4 metadata."
    )

if not hasattr(model, "named_steps"):

    raise TypeError(
        "Expected a scikit-learn Pipeline model."
    )

if "imputer" not in model.named_steps:

    raise ValueError(
        "Imputer not found in model pipeline."
    )

if "model" not in model.named_steps:

    raise ValueError(
        "Model estimator not found in pipeline."
    )

estimator = model.named_steps["model"]

print("Selected Model:", metadata.get("selected_model"))

print("Estimator:", type(estimator).__name__)

print("Expected Features:", len(feature_columns))


print("\nChecking Feature Compatibility...")

if len(feature_columns) != estimator.n_features_in_:

    raise ValueError(
        "Feature count mismatch between metadata and model."
    )

if hasattr(estimator, "feature_names_in_"):

    if list(estimator.feature_names_in_) != list(feature_columns):

        raise ValueError(
            "Feature names/order mismatch."
        )

print("Model Feature Compatibility: PASSED")


print("\nLoading Training Dataset...")

training_data = pd.read_csv(DATA_PATH)

if TARGET_COLUMN not in training_data.columns:

    raise ValueError(
        f"Target column missing: {TARGET_COLUMN}"
    )

missing_features = [
    col for col in feature_columns
    if col not in training_data.columns
]

if missing_features:

    raise ValueError(
        f"Training features missing: {missing_features}"
    )

print("Training Dataset Shape:", training_data.shape)

print("Training Feature Count:", len(feature_columns))


print("\nInitializing Magpie Featurizer...")

featurizer = ElementProperty.from_preset("magpie")

featurizer.set_n_jobs(1)

magpie_features = featurizer.feature_labels()

print("Magpie Feature Count:", len(magpie_features))


missing_magpie_features = [
    col for col in feature_columns
    if col not in magpie_features
]

if missing_magpie_features:

    raise ValueError(
        "Magpie featurizer is missing required model features: "
        f"{missing_magpie_features}"
    )

print("Magpie Feature Compatibility: PASSED")


def predict_material(formula):

    try:

        formula = str(formula).strip()

        if not formula:

            raise ValueError(
                "Chemical formula cannot be empty."
            )


        composition = Composition(formula)

        if composition.num_atoms <= 0:

            raise ValueError(
                "Invalid chemical composition."
            )

        for element, amount in composition.items():

            if not np.isfinite(float(amount)) or amount <= 0:

                raise ValueError(
                    "Invalid element quantity."
                )

        normalized_formula = composition.reduced_formula

        print(
            "\nValidated Formula:",
            normalized_formula
        )


        features = featurizer.featurize(composition)

        if len(features) != len(magpie_features):

            raise ValueError(
                "Generated Magpie feature count mismatch."
            )

        input_data = pd.DataFrame(
            [features],
            columns=magpie_features
        )


        input_data = input_data.reindex(
            columns=feature_columns
        )

        input_data = input_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        input_data = input_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        if input_data.shape[1] != estimator.n_features_in_:

            raise ValueError(
                "Prediction input feature count mismatch."
            )


        missing_count = int(
            input_data.isna().sum().sum()
        )

        print(
            "Missing Feature Values:",
            missing_count
        )


        prediction = float(
            model.predict(input_data)[0]
        )

        if not np.isfinite(prediction):

            raise ValueError(
                "Model generated an invalid prediction."
            )

        result = {

            "Formula": normalized_formula,

            "Input Formula": formula,

            "Predicted Band Gap (eV)": prediction,

            "Model": metadata.get("selected_model"),

            "Missing Feature Values": missing_count,

            "Prediction Time": datetime.now().isoformat()

        }

        return result

    except Exception as error:

        print("\nPrediction Error:", error)

        return None


def save_prediction(result):

    if result is None:

        return False

    try:

        prediction_df = pd.DataFrame([result])

        if PREDICTION_PATH.exists():

            prediction_df.to_csv(
                PREDICTION_PATH,
                mode="a",
                header=False,
                index=False
            )

        else:

            prediction_df.to_csv(
                PREDICTION_PATH,
                index=False
            )

        print(
            "\nPrediction History Saved:",
            PREDICTION_PATH.name
        )

        return True

    except Exception as error:

        print(
            "\nUnable to save prediction history:",
            error
        )

        return False


print("\nAvailable Example Materials:")

print("1. Al2O3")

print("2. SiO2")

print("3. TiO2")

print("4. CsGdO3")

print("5. Ag2HgI4")


formula = input(
    "\nEnter Chemical Composition: "
).strip()


result = predict_material(formula)


if result is not None:

    print("\n" + "=" * 55)

    print("MAT AI DISCOVERY - PREDICTION RESULT")

    print("=" * 55)

    print(
        "Material:",
        result["Formula"]
    )

    print(
        "Predicted Band Gap:",
        round(
            result["Predicted Band Gap (eV)"],
            4
        ),
        "eV"
    )

    print(
        "Model:",
        result["Model"]
    )

    print(
        "Missing Feature Values:",
        result["Missing Feature Values"]
    )

    print("=" * 55)

    save_prediction(result)

    print(
        "\nPrediction Completed Successfully!"
    )

else:

    print(
        "\nUnable to predict this composition."
    )


print("\n==========================================")

print("STEP 7 MATERIAL PREDICTION FINISHED")

print("==========================================")