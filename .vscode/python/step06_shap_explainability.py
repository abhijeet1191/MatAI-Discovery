import os
import json
import joblib
import warnings
import numpy as np

import pandas as pd

import matplotlib.pyplot as plt
import shap

from pathlib import Path
from datetime import datetime

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = RESULTS_DIR / "best_model.pkl"

METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

SHAP_DIR = RESULTS_DIR / "shap"

SHAP_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "gap expt"

GROUP_COLUMN = "reduced_formula"

RANDOM_STATE = 42

TEST_SIZE = 0.20

SHAP_SAMPLE_SIZE = 200

print("\n==========================================")
print("STEP 6 - SHAP EXPLAINABLE AI")
print("==========================================")


print("\nLoading Dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Model metadata not found: {METADATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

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

print("Dataset Shape:", df.shape)

print("Metadata Feature Count:", len(feature_columns))


print("\n========== DATA VALIDATION ==========")

required_columns = [
    TARGET_COLUMN,
    GROUP_COLUMN
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )

missing_features = [
    col for col in feature_columns
    if col not in df.columns
]

if missing_features:

    raise ValueError(
        f"Missing model features: {missing_features}"
    )

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_mask = (
    df[TARGET_COLUMN].notna()
    & df[GROUP_COLUMN].notna()
)

removed_rows = int((~valid_mask).sum())

df = df.loc[valid_mask].copy()

df[GROUP_COLUMN] = (
    df[GROUP_COLUMN].astype(str).str.strip()
)

df = df[
    df[GROUP_COLUMN] != ""
].copy()

df.reset_index(drop=True, inplace=True)

X = df[feature_columns].copy()

for column in feature_columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

if X.isna().all().any():

    empty_columns = X.columns[
        X.isna().all()
    ].tolist()

    raise ValueError(
        f"All-missing features: {empty_columns}"
    )

y = df[TARGET_COLUMN].copy()

groups = df[GROUP_COLUMN].copy()

print("Removed Invalid Rows:", removed_rows)

print("Feature Shape:", X.shape)

print("Target Shape:", y.shape)

print("Unique Compositions:", groups.nunique())


print("\n========== GROUP-AWARE SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices].copy()

X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()

y_test = y.iloc[test_indices].copy()

groups_train = groups.iloc[train_indices]

groups_test = groups.iloc[test_indices]

overlap = (
    set(groups_train)
    & set(groups_test)
)

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Training Unique Compositions:", groups_train.nunique())

print("Testing Unique Compositions:", groups_test.nunique())

print("Overlapping Compositions:", len(overlap))

if overlap:

    raise RuntimeError(
        "Composition leakage detected."
    )


print("\nLoading Step4 Champion Model...")

model = joblib.load(MODEL_PATH)

print("Model Loaded:", metadata.get("selected_model"))

if not hasattr(model, "named_steps"):

    raise TypeError(
        "Expected a scikit-learn Pipeline model."
    )

if "imputer" not in model.named_steps:

    raise ValueError(
        "Imputer step not found in model pipeline."
    )

if "model" not in model.named_steps:

    raise ValueError(
        "Estimator step not found in model pipeline."
    )

imputer = model.named_steps["imputer"]

estimator = model.named_steps["model"]

print("Estimator:", type(estimator).__name__)


print("\n========== FEATURE COMPATIBILITY ==========")

print("Dataset Features:", X.shape[1])

print("Metadata Features:", len(feature_columns))

print("Model Expected Features:", estimator.n_features_in_)

if X.shape[1] != estimator.n_features_in_:

    raise ValueError(
        "Feature count mismatch."
    )

if list(X.columns) != list(feature_columns):

    raise ValueError(
        "Feature ordering mismatch."
    )

if hasattr(estimator, "feature_names_in_"):

    if list(estimator.feature_names_in_) != list(feature_columns):

        raise ValueError(
            "Model feature names/order do not match metadata."
        )

print("Feature Compatibility: PASSED")


print("\nPreparing SHAP Input...")

X_test_imp = imputer.transform(X_test)

X_sample = X_test_imp[
    :min(SHAP_SAMPLE_SIZE, len(X_test_imp))
]

X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_columns
)

if len(X_sample_df) == 0:

    raise ValueError(
        "No samples available for SHAP analysis."
    )

print("SHAP Sample Shape:", X_sample_df.shape)


print("\nCreating SHAP Explainer...")

try:

    explainer = shap.TreeExplainer(estimator)

    shap_explanation = explainer(
        X_sample_df
    )

    shap_values = np.asarray(
        shap_explanation.values
    )

    base_values = np.asarray(
        shap_explanation.base_values
    )

except Exception as error:

    raise RuntimeError(
        f"SHAP explainer failed: {error}"
    )

if shap_values.ndim == 3:

    if shap_values.shape[-1] != 1:

        raise ValueError(
            "Unexpected multi-output SHAP values."
        )

    shap_values = shap_values[:, :, 0]

if shap_values.shape != X_sample_df.shape:

    raise ValueError(
        f"SHAP shape mismatch: {shap_values.shape}"
    )

print("SHAP Values Shape:", shap_values.shape)


print("\nGenerating Global Feature Importance...")

shap.summary_plot(
    shap_values,
    X_sample_df,
    feature_names=feature_columns,
    plot_type="bar",
    show=False,
    max_display=20
)

plt.title(
    "SHAP Global Feature Importance"
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nGenerating SHAP Summary Plot...")

shap.summary_plot(
    shap_values,
    X_sample_df,
    feature_names=feature_columns,
    show=False,
    max_display=20
)

plt.title(
    "SHAP Summary Plot"
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nCalculating Feature Importance...")

importance = np.abs(
    shap_values
).mean(axis=0)

importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "SHAP Importance": importance

})

importance_df = importance_df.sort_values(
    by="SHAP Importance",
    ascending=False
).reset_index(drop=True)

importance_df["Rank"] = (
    np.arange(1, len(importance_df) + 1)
)

importance_df = importance_df[
    [
        "Rank",
        "Feature",
        "SHAP Importance"
    ]
]

print("\nTop 20 Important Features:")

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    SHAP_DIR / "shap_feature_ranking.csv",
    index=False
)


print("\nGenerating Individual Prediction Explanation...")

individual_index = 0

individual_shap = shap_explanation[
    individual_index
]

individual_values = shap_values[
    individual_index
]

individual_base_value = float(
    np.asarray(
        individual_shap.base_values
    ).reshape(-1)[0]
)

individual_prediction = float(
    model.predict(
        X_test.iloc[[individual_index]]
    )[0]
)

individual_actual = float(
    y_test.iloc[individual_index]
)

individual_formula = str(
    groups_test.iloc[individual_index]
)

print("\nIndividual Material:", individual_formula)

print("Actual Band Gap:", individual_actual)

print("Predicted Band Gap:", individual_prediction)

print("SHAP Base Value:", individual_base_value)


print("\nGenerating SHAP Waterfall Plot...")

plt.figure(figsize=(12, 8))

shap.plots.waterfall(
    individual_shap,
    max_display=15,
    show=False
)

plt.title(
    f"SHAP Explanation - {individual_formula}"
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


contribution_df = pd.DataFrame({

    "Feature": feature_columns,

    "Feature Value": X_sample_df.iloc[
        individual_index
    ].values,

    "SHAP Contribution": individual_values

})

contribution_df["Absolute Contribution"] = np.abs(
    contribution_df["SHAP Contribution"]
)

contribution_df["Impact"] = np.where(
    contribution_df["SHAP Contribution"] > 0,
    "Increases Prediction",
    np.where(
        contribution_df["SHAP Contribution"] < 0,
        "Decreases Prediction",
        "No Impact"
    )
)

contribution_df = contribution_df.sort_values(
    by="Absolute Contribution",
    ascending=False
).reset_index(drop=True)

contribution_df["Rank"] = (
    np.arange(1, len(contribution_df) + 1)
)

top15_df = contribution_df.head(15).copy()

top15_df = top15_df[
    [
        "Rank",
        "Feature",
        "Feature Value",
        "SHAP Contribution",
        "Absolute Contribution",
        "Impact"
    ]
]

print("\nTop 15 Individual Feature Contributions:")

print(
    top15_df.to_string(index=False)
)

top15_df.to_csv(
    SHAP_DIR / "individual_top15_contributions.csv",
    index=False
)

contribution_df.to_csv(
    SHAP_DIR / "individual_all_contributions.csv",
    index=False
)


individual_summary = {

    "formula": individual_formula,

    "actual_band_gap": individual_actual,

    "predicted_band_gap": individual_prediction,

    "prediction_error": float(
        individual_actual - individual_prediction
    ),

    "shap_base_value": individual_base_value,

    "feature_count": len(feature_columns),

    "top_increasing_features": (
        contribution_df[
            contribution_df["Impact"] == "Increases Prediction"
        ]
        .head(15)["Feature"]
        .tolist()
    ),

    "top_decreasing_features": (
        contribution_df[
            contribution_df["Impact"] == "Decreases Prediction"
        ]
        .head(15)["Feature"]
        .tolist()
    ),

    "explanation_note": (
        "Positive SHAP values increase the model prediction "
        "relative to its base value; negative SHAP values decrease it."
    )
}

with open(
    SHAP_DIR / "individual_prediction_explanation.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        individual_summary,
        file,
        indent=4
    )


test_predictions = model.predict(X_test)

test_mae = mean_absolute_error(
    y_test,
    test_predictions
)

test_r2 = r2_score(
    y_test,
    test_predictions
)

summary = {

    "step": "Step 6 - SHAP Explainable AI",

    "status": "SUCCESS",

    "model": metadata.get("selected_model"),

    "estimator": type(estimator).__name__,

    "dataset_samples": len(df),

    "feature_count": len(feature_columns),

    "shap_samples": len(X_sample_df),

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "overlapping_compositions": len(overlap),

    "test_mae": float(test_mae),

    "test_r2": float(test_r2),

    "individual_formula": individual_formula,

    "individual_actual": individual_actual,

    "individual_prediction": individual_prediction,

    "outputs": [

        "shap_feature_importance.png",

        "shap_summary.png",

        "shap_feature_ranking.csv",

        "shap_waterfall.png",

        "individual_top15_contributions.csv",

        "individual_all_contributions.csv",

        "individual_prediction_explanation.json",

        "shap_analysis_audit.json"

    ],

    "completed_at": datetime.now().isoformat()
}

with open(
    SHAP_DIR / "shap_analysis_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


print("\n========== STEP 6 OUTPUT VERIFICATION ==========")

required_files = [

    "shap_feature_importance.png",

    "shap_summary.png",

    "shap_feature_ranking.csv",

    "shap_waterfall.png",

    "individual_top15_contributions.csv",

    "individual_all_contributions.csv",

    "individual_prediction_explanation.json",

    "shap_analysis_audit.json"

]

all_saved = True

for filename in required_files:

    file_path = SHAP_DIR / filename

    if (
        file_path.exists()
        and file_path.stat().st_size > 0
    ):

        print("[OK]", filename)

    else:

        print("[MISSING]", filename)

        all_saved = False


print("\n==========================================")

print("MODEL:", metadata.get("selected_model"))

print("FEATURES:", len(feature_columns))

print("SHAP SAMPLES:", len(X_sample_df))

print("TEST MAE:", test_mae)

print("TEST R2:", test_r2)

if all_saved and len(overlap) == 0:

    print("\nSTEP 6 COMPLETED SUCCESSFULLY!")

else:

    print("\nSTEP 6 OUTPUT VERIFICATION FAILED!")

print("==========================================")