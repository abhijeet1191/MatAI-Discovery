from pathlib import Path
import json
import warnings
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    cross_validate
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

TARGET_COLUMN = "gap expt"
GROUP_COLUMN = "reduced_formula"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_pipeline(estimator):

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", clone(estimator))
    ])


def calculate_metrics(y_true, y_pred):

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "R2 Score": float(
            r2_score(y_true, y_pred)
        ) if len(y_true) >= 2 else np.nan
    }


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


print("\nLoading Dataset...")

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.astype(str).str.strip()

print("Original Dataset Shape:", df.shape)

if df.empty:

    raise ValueError("Dataset is empty.")

if df.columns.duplicated().any():

    raise ValueError("Duplicate column names found.")

required_columns = [
    TARGET_COLUMN,
    GROUP_COLUMN
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise KeyError(
        f"Missing required columns: {missing_columns}"
    )


df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="coerce"
)

df[GROUP_COLUMN] = (
    df[GROUP_COLUMN]
    .astype("string")
    .str.strip()
)

valid_mask = (
    df[TARGET_COLUMN].notna()
    & np.isfinite(
        df[TARGET_COLUMN].to_numpy(dtype=float)
    )
    & df[GROUP_COLUMN].notna()
    & df[GROUP_COLUMN].ne("")
)

removed_rows = int((~valid_mask).sum())

df = df.loc[valid_mask].copy()

if df.empty:

    raise ValueError(
        "No valid rows remain after data validation."
    )

groups = (
    df[GROUP_COLUMN]
    .astype(str)
    .reset_index(drop=True)
)

y = (
    df[TARGET_COLUMN]
    .astype(float)
    .reset_index(drop=True)
)

X = df.drop(
    columns=[
        TARGET_COLUMN,
        "composition",
        GROUP_COLUMN
    ],
    errors="ignore"
).copy()


print("\n========== FEATURE VALIDATION ==========")

for column in X.columns:

    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

all_missing_columns = (
    X.columns[X.isna().all()].tolist()
)

X = X.drop(
    columns=all_missing_columns
)

constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

X = X.drop(
    columns=constant_columns
)

if X.empty:

    raise ValueError(
        "No usable feature columns remain."
    )

X = X.reset_index(drop=True)
y = y.reset_index(drop=True)
groups = groups.reset_index(drop=True)

feature_columns = X.columns.tolist()

print("Removed Invalid Rows:", removed_rows)
print("Removed All-Missing Features:", len(all_missing_columns))
print("Removed Constant Features:", len(constant_columns))

print("Final Dataset Shape:", X.shape)
print("Target Shape:", y.shape)
print("Feature Count:", len(feature_columns))
print("Unique Compositions:", groups.nunique())

if groups.nunique() < N_SPLITS + 1:

    raise ValueError(
        "Not enough unique compositions for GroupShuffleSplit "
        "and GroupKFold validation."
    )


print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

groups_train = groups.iloc[train_idx].copy()
groups_test = groups.iloc[test_idx].copy()

overlap = (
    set(groups_train.unique())
    & set(groups_test.unique())
)

if overlap:

    raise RuntimeError(
        "Composition leakage detected!"
    )

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print(
    "Training Unique Compositions:",
    groups_train.nunique()
)

print(
    "Testing Unique Compositions:",
    groups_test.nunique()
)

print("Overlapping Compositions:", len(overlap))


models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


try:

    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    print("\nXGBoost Successfully Loaded.")

except ImportError:

    print(
        "\nXGBoost Not Installed. "
        "Continuing Without XGBoost."
    )


models["Dummy Baseline"] = DummyRegressor(
    strategy="mean"
)


print("\n========== GROUP K-FOLD CROSS VALIDATION ==========")

cv = GroupKFold(
    n_splits=N_SPLITS
)

cv_results = []

for name, model in models.items():

    print("\nCross Validating:", name)

    pipeline = make_pipeline(model)

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1,
        error_score="raise"
    )

    mae_scores = -scores["test_MAE"]
    rmse_scores = -scores["test_RMSE"]
    r2_scores = scores["test_R2"]

    cv_results.append({

        "Model": name,

        "CV MAE Mean": np.mean(mae_scores),
        "CV MAE Std": np.std(mae_scores),

        "CV RMSE Mean": np.mean(rmse_scores),
        "CV RMSE Std": np.std(rmse_scores),

        "CV R2 Mean": np.mean(r2_scores),
        "CV R2 Std": np.std(r2_scores)

    })


cv_results_df = pd.DataFrame(cv_results)

cv_results_df = cv_results_df.sort_values(
    by="CV MAE Mean",
    ascending=True
)

cv_results_df.to_csv(
    RESULTS_DIR / "cross_validation_results.csv",
    index=False
)

print("\nCROSS VALIDATION RESULTS")

print(
    cv_results_df.to_string(index=False)
)


print("\n========== HOLDOUT TEST EVALUATION ==========")

test_results = []
predictions = {}

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = make_pipeline(model)

    pipeline.fit(
        X_train,
        y_train
    )

    y_pred = np.asarray(
        pipeline.predict(X_test),
        dtype=float
    ).reshape(-1)

    if len(y_pred) != len(y_test):

        raise ValueError(
            f"Invalid prediction length for {name}."
        )

    if not np.isfinite(y_pred).all():

        raise ValueError(
            f"Non-finite predictions generated by {name}."
        )

    metrics = calculate_metrics(
        y_test,
        y_pred
    )

    test_results.append({
        "Model": name,
        **metrics
    })

    predictions[name] = y_pred

    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print("R2 Score:", metrics["R2 Score"])


test_results_df = pd.DataFrame(
    test_results
)

test_results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

combined_results = cv_results_df.merge(
    test_results_df,
    on="Model",
    how="left"
)

combined_results.to_csv(
    RESULTS_DIR / "model_training_summary.csv",
    index=False
)

print("\nMODEL COMPARISON")

print(
    test_results_df.to_string(index=False)
)


print("\n========== BEST MODEL SELECTION ==========")

best_model_name = cv_results_df.iloc[0]["Model"]

best_estimator = models[best_model_name]

best_pipeline = make_pipeline(
    best_estimator
)

best_pipeline.fit(
    X_train,
    y_train
)

best_predictions = np.asarray(
    best_pipeline.predict(X_test),
    dtype=float
).reshape(-1)

best_metrics = calculate_metrics(
    y_test,
    best_predictions
)

print("Selected Model:", best_model_name)

print(
    "Selection Metric: Lowest GroupKFold CV MAE"
)

print("Test Metrics:", best_metrics)


joblib.dump(
    best_pipeline,
    RESULTS_DIR / "best_model.pkl"
)

# Legacy filename retained for existing app compatibility.
joblib.dump(
    best_pipeline,
    RESULTS_DIR / "best_extra_trees_model.pkl"
)

metadata = {

    "selected_model": best_model_name,

    "target_column": TARGET_COLUMN,

    "group_column": GROUP_COLUMN,

    "feature_columns": feature_columns,

    "n_features": len(feature_columns),

    "split_method": "GroupShuffleSplit",

    "cv_method": "GroupKFold",

    "cv_splits": N_SPLITS,

    "selection_metric": "CV MAE",

    "random_state": RANDOM_STATE,

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "training_unique_compositions": int(
        groups_train.nunique()
    ),

    "testing_unique_compositions": int(
        groups_test.nunique()
    ),

    "holdout_metrics": best_metrics

}

save_json(
    metadata,
    RESULTS_DIR / "best_model_metadata.json"
)

print("\nModel Saved Successfully.")

print("Selected Model:", best_model_name)


print("\n========== NON-ZERO BAND GAP CV ==========")

nonzero_mask = y_train > 0

X_nonzero = X_train.loc[
    nonzero_mask
]

y_nonzero = y_train.loc[
    nonzero_mask
]

groups_nonzero = groups_train.loc[
    nonzero_mask
]

nonzero_results = []

unique_nonzero_groups = groups_nonzero.nunique()

print("Non-Zero Samples:", len(X_nonzero))

print(
    "Non-Zero Unique Compositions:",
    unique_nonzero_groups
)

if unique_nonzero_groups >= N_SPLITS:

    cv_nonzero = GroupKFold(
        n_splits=N_SPLITS
    )

    for name, model in models.items():

        print("\nEvaluating:", name)

        scores = cross_validate(
            make_pipeline(model),
            X_nonzero,
            y_nonzero,
            groups=groups_nonzero,
            cv=cv_nonzero,
            scoring={
                "MAE": "neg_mean_absolute_error",
                "RMSE": "neg_root_mean_squared_error",
                "R2": "r2"
            },
            n_jobs=1,
            error_score="raise"
        )

        nonzero_results.append({

            "Model": name,

            "Samples": len(y_nonzero),

            "Unique Compositions": unique_nonzero_groups,

            "MAE": -scores["test_MAE"].mean(),

            "RMSE": -scores["test_RMSE"].mean(),

            "R2 Score": scores["test_R2"].mean()

        })

else:

    print(
        "Non-zero CV skipped: insufficient unique compositions."
    )


nonzero_results_df = pd.DataFrame(
    nonzero_results
)

nonzero_results_df.to_csv(
    RESULTS_DIR / "nonzero_cross_validation_results.csv",
    index=False
)

if not nonzero_results_df.empty:

    print(
        nonzero_results_df.to_string(index=False)
    )

print("\n========== FINAL OUTPUT SAVING ==========")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

actual_values = np.asarray(y_test)
predicted_values = np.asarray(best_predictions)

prediction_df = pd.DataFrame({
    "Composition": df.loc[X_test.index, "reduced_formula"].values,
    "Actual": actual_values,
    "Predicted": predicted_values
})

prediction_df.to_csv(
    RESULTS_DIR / "predictions.csv",
    index=False
)

prediction_df[["Composition", "Actual", "Predicted"]].to_csv(
    RESULTS_DIR / "actual_vs_predicted.csv",
    index=False
)

residuals = actual_values - predicted_values

residual_df = pd.DataFrame({
    "Composition": df.loc[X_test.index, "reduced_formula"].values,
    "Actual": actual_values,
    "Predicted": predicted_values,
    "Residual": residuals,
    "Absolute Error": np.abs(residuals)
})

residual_df.to_csv(
    RESULTS_DIR / "residual_analysis.csv",
    index=False
)

plt.figure(figsize=(9, 6))

plt.scatter(predicted_values, residuals, alpha=0.5)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Band Gap (eV)")
plt.ylabel("Residual Error (eV)")
plt.title(f"Residual Analysis - {best_model_name}")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "residual_analysis.png", dpi=300)
plt.close()

plt.figure(figsize=(9, 6))

plt.hist(residuals, bins=30, edgecolor="black")

plt.xlabel("Prediction Error (eV)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "prediction_error.png", dpi=300)
plt.close()

final_mae = mean_absolute_error(actual_values, predicted_values)
final_rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
final_r2 = r2_score(actual_values, predicted_values)

evaluation_df = pd.DataFrame([{
    "Best Model": best_model_name,
    "MAE": final_mae,
    "RMSE": final_rmse,
    "R2 Score": final_r2
}])

evaluation_df.to_csv(
    RESULTS_DIR / "evaluation_metrics.csv",
    index=False
)

metadata = {
    "selected_model": str(best_model_name),
    "target_column": TARGET_COLUMN,
    "group_column": GROUP_COLUMN,
    "feature_columns": list(feature_columns),
    "feature_count": len(feature_columns),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "training_unique_compositions": int(
        df.loc[X_train.index, GROUP_COLUMN].nunique()
    ),
    "testing_unique_compositions": int(
        df.loc[X_test.index, GROUP_COLUMN].nunique()
    ),
    "test_metrics": {
        "MAE": float(final_mae),
        "RMSE": float(final_rmse),
        "R2 Score": float(final_r2)
    },
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "created_at": datetime.now().isoformat()
}

with open(
    RESULTS_DIR / "best_model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

audit = {
    "step": "Step 4 - Model Training",
    "status": "SUCCESS",
    "dataset_shape": list(df.shape),
    "feature_count": int(len(feature_columns)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "overlapping_compositions": int(
        len(
            set(df.loc[X_train.index, GROUP_COLUMN])
            & set(df.loc[X_test.index, GROUP_COLUMN])
        )
    ),
    "selected_model": str(best_model_name),
    "test_metrics": {
        "MAE": float(final_mae),
        "RMSE": float(final_rmse),
        "R2 Score": float(final_r2)
    },
    "output_files": [
        "best_model.pkl",
        "best_extra_trees_model.pkl",
        "best_model_metadata.json",
        "predictions.csv",
        "actual_vs_predicted.csv",
        "residual_analysis.csv",
        "residual_analysis.png",
        "prediction_error.png",
        "evaluation_metrics.csv",
        "step4_training_audit.json"
    ],
    "completed_at": datetime.now().isoformat()
}

with open(
    RESULTS_DIR / "step4_training_audit.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(audit, file, indent=4)

print("\n========== STEP 4 OUTPUT VERIFICATION ==========")

required_files = [
    "best_model.pkl",
    "best_extra_trees_model.pkl",
    "best_model_metadata.json",
    "predictions.csv",
    "actual_vs_predicted.csv",
    "residual_analysis.csv",
    "residual_analysis.png",
    "prediction_error.png",
    "evaluation_metrics.csv",
    "step4_training_audit.json"
]

all_saved = True

for filename in required_files:
    file_path = RESULTS_DIR / filename

    if file_path.exists() and file_path.stat().st_size > 0:
        print(f"[OK] {filename}")
    else:
        print(f"[MISSING] {filename}")
        all_saved = False

print("\nSelected Model:", best_model_name)
print("MAE:", final_mae)
print("RMSE:", final_rmse)
print("R2 Score:", final_r2)

if all_saved:
    print("\nSTEP 4 COMPLETED SUCCESSFULLY!")
else:
    print("\nSTEP 4 OUTPUT VERIFICATION FAILED!")