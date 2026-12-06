import json
import joblib
import warnings
import numpy as np

import pandas as pd

from pathlib import Path
from datetime import datetime

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = RESULTS_DIR / "best_model.pkl"

METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

OOF_PATH = RESULTS_DIR / "oof_predictions.csv"

TIO2_PATH = RESULTS_DIR / "tio2_oof_validation.csv"

METRICS_PATH = RESULTS_DIR / "step8_oof_metrics.csv"

FOLD_PATH = RESULTS_DIR / "step8_fold_results.csv"

AUDIT_PATH = RESULTS_DIR / "step8_oof_audit.json"

TARGET_COLUMN = "gap expt"

GROUP_COLUMN = "reduced_formula"

COMPOSITION_COLUMN = "composition"

N_SPLITS = 5

RANDOM_STATE = 42


print("\n" + "=" * 55)

print("STEP 8 - GROUP-AWARE OOF VALIDATION")

print("=" * 55)


print("\nChecking Required Files...")

for path in [
    DATA_PATH,
    MODEL_PATH,
    METADATA_PATH
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print("[OK]", path.name)


print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)

print("Original Dataset Shape:", df.shape)

feature_columns = metadata.get("feature_columns")

if not feature_columns:

    raise ValueError(
        "Feature columns missing from Step4 metadata."
    )

required_columns = [
    TARGET_COLUMN,
    GROUP_COLUMN,
    COMPOSITION_COLUMN
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column missing: {column}"
        )


print("\n========== DATA VALIDATION ==========")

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
    & df[COMPOSITION_COLUMN].notna()
)

removed_rows = int((~valid_mask).sum())

df = df.loc[valid_mask].copy()

df[GROUP_COLUMN] = (
    df[GROUP_COLUMN].astype(str).str.strip()
)

df[COMPOSITION_COLUMN] = (
    df[COMPOSITION_COLUMN].astype(str).str.strip()
)

df = df[
    (df[GROUP_COLUMN] != "")
    & (df[COMPOSITION_COLUMN] != "")
].copy()

df.reset_index(drop=True, inplace=True)

missing_features = [
    column
    for column in feature_columns
    if column not in df.columns
]

if missing_features:

    raise ValueError(
        f"Missing model features: {missing_features}"
    )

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

all_missing = X.columns[
    X.isna().all()
].tolist()

if all_missing:

    raise ValueError(
        f"All-missing model features: {all_missing}"
    )

y = df[TARGET_COLUMN].copy()

groups = df[GROUP_COLUMN].copy()

print("Removed Invalid Rows:", removed_rows)

print("Final Dataset Shape:", df.shape)

print("Feature Count:", X.shape[1])

print("Target Shape:", y.shape)

print("Total Samples:", len(df))

print("Unique Compositions:", groups.nunique())


print("\nLoading Step4 Champion Model...")

base_model = joblib.load(MODEL_PATH)

print(
    "Selected Model:",
    metadata.get("selected_model")
)

if not hasattr(base_model, "named_steps"):

    raise TypeError(
        "Expected a scikit-learn Pipeline."
    )

if "imputer" not in base_model.named_steps:

    raise ValueError(
        "Imputer missing from saved model."
    )

if "model" not in base_model.named_steps:

    raise ValueError(
        "Estimator missing from saved model."
    )

estimator = base_model.named_steps["model"]

if X.shape[1] != estimator.n_features_in_:

    raise ValueError(
        "Feature count mismatch between dataset and model."
    )

if hasattr(estimator, "feature_names_in_"):

    if list(estimator.feature_names_in_) != list(feature_columns):

        raise ValueError(
            "Feature names/order mismatch."
        )

print("Estimator:", type(estimator).__name__)

print("Model Feature Count:", estimator.n_features_in_)

print("Feature Compatibility: PASSED")


print("\n========== GROUP K-FOLD SETUP ==========")

if groups.nunique() < N_SPLITS:

    raise ValueError(
        f"At least {N_SPLITS} unique compositions are required."
    )

cv = GroupKFold(
    n_splits=N_SPLITS
)

oof_predictions = np.full(
    len(X),
    np.nan,
    dtype=float
)

fold_numbers = np.full(
    len(X),
    -1,
    dtype=int
)

fold_results = []

print("Number of Folds:", N_SPLITS)

print("Validation Strategy: GroupKFold")

print("Total Unique Groups:", groups.nunique())


print("\n========== GENERATING OOF PREDICTIONS ==========")

for fold_number, (train_idx, valid_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print("\n--------------------------------------")

    print("Processing Fold:", fold_number)

    X_train = X.iloc[train_idx]

    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]

    y_valid = y.iloc[valid_idx]

    train_groups = groups.iloc[train_idx]

    valid_groups = groups.iloc[valid_idx]

    overlap = (
        set(train_groups)
        & set(valid_groups)
    )

    print("Training Samples:", len(train_idx))

    print("Validation Samples:", len(valid_idx))

    print("Training Unique Groups:", train_groups.nunique())

    print("Validation Unique Groups:", valid_groups.nunique())

    print("Overlapping Groups:", len(overlap))

    if overlap:

        raise RuntimeError(
            f"Group leakage detected in fold {fold_number}."
        )


    fold_model = clone(base_model)

    fold_model.fit(
        X_train,
        y_train
    )

    predictions = fold_model.predict(
        X_valid
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if not np.isfinite(predictions).all():

        raise ValueError(
            f"Invalid predictions in fold {fold_number}."
        )

    oof_predictions[valid_idx] = predictions

    fold_numbers[valid_idx] = fold_number

    fold_mae = mean_absolute_error(
        y_valid,
        predictions
    )

    fold_rmse = np.sqrt(
        mean_squared_error(
            y_valid,
            predictions
        )
    )

    fold_r2 = (
        r2_score(y_valid, predictions)
        if y_valid.nunique() > 1
        else np.nan
    )

    fold_results.append({

        "Fold": fold_number,

        "Training Samples": len(train_idx),

        "Validation Samples": len(valid_idx),

        "Training Unique Groups": train_groups.nunique(),

        "Validation Unique Groups": valid_groups.nunique(),

        "Overlapping Groups": len(overlap),

        "MAE": fold_mae,

        "RMSE": fold_rmse,

        "R2 Score": fold_r2

    })

    print("Fold MAE:", round(fold_mae, 6))

    print("Fold RMSE:", round(fold_rmse, 6))

    print("Fold R2:", round(fold_r2, 6))


print("\n========== OOF COVERAGE VALIDATION ==========")

if np.isnan(oof_predictions).any():

    raise RuntimeError(
        "Some samples did not receive OOF predictions."
    )

if (fold_numbers == -1).any():

    raise RuntimeError(
        "Some samples do not have a validation fold."
    )

if len(oof_predictions) != len(df):

    raise RuntimeError(
        "OOF prediction count mismatch."
    )

print("Total Samples:", len(df))

print("Predicted Samples:", len(oof_predictions))

print("Unpredicted Samples:", np.isnan(oof_predictions).sum())

print("OOF Coverage: 100%")


print("\n========== OVERALL OOF RESULTS ==========")

mae = mean_absolute_error(
    y,
    oof_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y,
        oof_predictions
    )
)

r2 = r2_score(
    y,
    oof_predictions
)

print("MAE:", mae)

print("RMSE:", rmse)

print("R2 Score:", r2)


oof_df = pd.DataFrame({

    "Composition": df[COMPOSITION_COLUMN],

    "Reduced Formula": df[GROUP_COLUMN],

    "Actual Band Gap": y,

    "OOF Predicted Band Gap": oof_predictions,

    "Absolute Error": np.abs(
        y.to_numpy() - oof_predictions
    ),

    "Fold": fold_numbers

})

oof_df.to_csv(
    OOF_PATH,
    index=False
)

print("\nOOF Predictions Saved:", OOF_PATH.name)


fold_df = pd.DataFrame(
    fold_results
)

fold_df.to_csv(
    FOLD_PATH,
    index=False
)

print("\n========== FOLD RESULTS ==========")

print(
    fold_df.to_string(index=False)
)


print("\n========== TiO2 OOF VALIDATION ==========")

tio2_rows = oof_df[
    oof_df["Reduced Formula"]
    .astype(str)
    .str.strip()
    == "TiO2"
].copy()

if not tio2_rows.empty:

    print(
        tio2_rows.to_string(index=False)
    )

    tio2_mae = mean_absolute_error(
        tio2_rows["Actual Band Gap"],
        tio2_rows["OOF Predicted Band Gap"]
    )

    print("\nTiO2 Record Count:", len(tio2_rows))

    print("TiO2 MAE:", tio2_mae)

else:

    print("TiO2 record not found.")

tio2_rows.to_csv(
    TIO2_PATH,
    index=False
)

print("TiO2 Validation Saved:", TIO2_PATH.name)


metrics_df = pd.DataFrame([{

    "Model": metadata.get("selected_model"),

    "Estimator": type(estimator).__name__,

    "Samples": len(df),

    "Unique Compositions": groups.nunique(),

    "Features": X.shape[1],

    "Folds": N_SPLITS,

    "MAE": mae,

    "RMSE": rmse,

    "R2 Score": r2,

    "OOF Coverage (%)": 100.0

}])

metrics_df.to_csv(
    METRICS_PATH,
    index=False
)


audit = {

    "step": "Step 8 - Group-Aware OOF Validation",

    "status": "SUCCESS",

    "model": metadata.get("selected_model"),

    "estimator": type(estimator).__name__,

    "dataset_samples": len(df),

    "removed_invalid_rows": removed_rows,

    "feature_count": X.shape[1],

    "unique_compositions": int(groups.nunique()),

    "number_of_folds": N_SPLITS,

    "validation_method": "GroupKFold",

    "oof_coverage_percent": 100.0,

    "unpredicted_samples": 0,

    "overlapping_compositions": 0,

    "mae": float(mae),

    "rmse": float(rmse),

    "r2_score": float(r2),

    "tio2_records": len(tio2_rows),

    "outputs": [

        OOF_PATH.name,

        TIO2_PATH.name,

        METRICS_PATH.name,

        FOLD_PATH.name,

        AUDIT_PATH.name

    ],

    "completed_at": datetime.now().isoformat()

}

with open(
    AUDIT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )


print("\n========== STEP 8 OUTPUT VERIFICATION ==========")

required_outputs = [

    OOF_PATH,

    TIO2_PATH,

    METRICS_PATH,

    FOLD_PATH,

    AUDIT_PATH

]

all_saved = True

for path in required_outputs:

    if path.exists() and path.stat().st_size > 0:

        print("[OK]", path.name)

    else:

        print("[MISSING]", path.name)

        all_saved = False


print("\n" + "=" * 55)

print("STEP 8 - FINAL SUMMARY")

print("=" * 55)

print("Model:", metadata.get("selected_model"))

print("Validation: GroupKFold")

print("Samples:", len(df))

print("Features:", X.shape[1])

print("Folds:", N_SPLITS)

print("MAE:", round(mae, 6))

print("RMSE:", round(rmse, 6))

print("R2 Score:", round(r2, 6))

print("OOF Coverage: 100%")

print("Overlapping Compositions: 0")

if all_saved:

    print("\nSTEP 8 COMPLETED SUCCESSFULLY!")

else:

    print("\nSTEP 8 OUTPUT VERIFICATION FAILED!")

print("=" * 55)