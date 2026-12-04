import os
import json
import joblib
import warnings
import numpy as np

import pandas as pd

from pathlib import Path
from datetime import datetime
from scipy.stats import randint

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor
)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

METADATA_PATH = RESULTS_DIR / "best_model_metadata.json"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "gap expt"
GROUP_COLUMN = "reduced_formula"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_ITER = 12

print("\n==========================================")
print("STEP 5 - HYPERPARAMETER TUNING")
print("==========================================")


print("\nLoading Dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"Step 4 metadata not found: {METADATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    step4_metadata = json.load(file)

feature_columns = step4_metadata.get("feature_columns")

if not feature_columns:
    raise ValueError(
        "Feature columns missing from Step 4 metadata."
    )

print("Original Dataset Shape:", df.shape)

required_columns = [
    TARGET_COLUMN,
    GROUP_COLUMN
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

missing_features = [
    col for col in feature_columns
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Step 4 features missing from dataset: {missing_features}"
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

y = df[TARGET_COLUMN].copy()

groups = df[GROUP_COLUMN].copy()

if X.isna().all().any():
    empty_columns = X.columns[
        X.isna().all()
    ].tolist()

    raise ValueError(
        f"All-missing features found: {empty_columns}"
    )

if X.shape[1] != len(feature_columns):
    raise ValueError(
        "Feature count mismatch with Step 4 metadata."
    )

if groups.nunique() < N_SPLITS:
    raise ValueError(
        "Not enough unique compositions for GroupKFold."
    )

print("Removed Invalid Rows:", removed_rows)
print("Final Dataset Shape:", df.shape)
print("Feature Count:", X.shape[1])
print("Total Samples:", len(X))
print("Unique Compositions:", groups.nunique())


print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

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

groups_train = groups.iloc[train_indices].copy()
groups_test = groups.iloc[test_indices].copy()

overlap = set(groups_train) & set(groups_test)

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

if overlap:
    raise RuntimeError(
        "Data leakage detected: compositions overlap."
    )


cv = GroupKFold(
    n_splits=N_SPLITS
)


try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True

    print("\nXGBoost Successfully Loaded.")

except ImportError:

    XGBOOST_AVAILABLE = False

    print(
        "\nWARNING: XGBoost unavailable. "
        "Other models will continue."
    )


models = {

    "Random Forest": {

        "pipeline": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]),

        "params": {

            "model__n_estimators": [
                200, 300, 500
            ],

            "model__max_depth": [
                10, 20, None
            ],

            "model__min_samples_split": [
                2, 5, 10
            ],

            "model__min_samples_leaf": [
                1, 2, 4
            ],

            "model__max_features": [
                0.7, 1.0
            ]
        }
    },


    "Extra Trees": {

        "pipeline": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                ExtraTreesRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]),

        "params": {

            "model__n_estimators": [
                200, 300, 500
            ],

            "model__max_depth": [
                10, 20, None
            ],

            "model__min_samples_split": [
                2, 5, 10
            ],

            "model__min_samples_leaf": [
                1, 2, 4
            ],

            "model__max_features": [
                0.7, 1.0
            ]
        }
    }

}


if XGBOOST_AVAILABLE:

    models["XGBoost"] = {

        "pipeline": Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "model",
                XGBRegressor(
                    random_state=RANDOM_STATE,
                    objective="reg:squarederror",
                    n_jobs=1,
                    verbosity=0
                )
            )
        ]),

        "params": {

            "model__n_estimators": [
                300, 500, 700
            ],

            "model__max_depth": randint(3, 9),

            "model__learning_rate": [
                0.03, 0.05, 0.08
            ],

            "model__subsample": [
                0.7, 0.85, 1.0
            ],

            "model__colsample_bytree": [
                0.7, 0.85, 1.0
            ],

            "model__min_child_weight": [
                1, 3, 5
            ],

            "model__reg_lambda": [
                0.5, 1, 3
            ]
        }
    }



results = []

best_models = {}

search_details = []

for model_name, config in models.items():

    print("\n==========================================")
    print("TUNING:", model_name)
    print("==========================================")

    search = RandomizedSearchCV(

        estimator=config["pipeline"],

        param_distributions=config["params"],

        n_iter=N_ITER,

        scoring="neg_mean_absolute_error",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        verbose=1,

        refit=True,

        return_train_score=True,

        error_score="raise"
    )

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_

    best_models[model_name] = best_model

    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    best_cv_mae = -search.best_score_

    best_cv_std = search.cv_results_[
        "std_test_score"
    ][search.best_index_]

    best_train_mae = -search.cv_results_[
        "mean_train_score"
    ][search.best_index_]

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest GroupKFold CV MAE:", best_cv_mae)

    print("Training CV MAE:", best_train_mae)

    print("CV MAE Standard Deviation:", best_cv_std)

    print("\nTest MAE:", mae)
    print("Test RMSE:", rmse)
    print("Test R2:", r2)

    results.append({

        "Model": model_name,

        "Best CV MAE": best_cv_mae,

        "CV MAE Std": best_cv_std,

        "Training CV MAE": best_train_mae,

        "Test MAE": mae,

        "Test RMSE": rmse,

        "Test R2": r2,

        "Best Parameters": json.dumps(
            search.best_params_,
            default=str
        )
    })

    search_details.append({

        "Model": model_name,

        "Best CV MAE": best_cv_mae,

        "Best Parameters": json.dumps(
            search.best_params_,
            default=str
        ),

        "Best CV Index": int(
            search.best_index_
        ),

        "Total Candidates": len(
            search.cv_results_["params"]
        )
    })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Best CV MAE",
    ascending=True
).reset_index(drop=True)

print("\n========== OPTIMIZED MODEL COMPARISON ==========")

print(
    results_df[
        [
            "Model",
            "Best CV MAE",
            "CV MAE Std",
            "Test MAE",
            "Test RMSE",
            "Test R2"
        ]
    ].to_string(index=False)
)

results_df.to_csv(
    RESULTS_DIR / "improved_model_comparison.csv",
    index=False
)

search_details_df = pd.DataFrame(
    search_details
)

search_details_df.to_csv(
    RESULTS_DIR / "step5_search_details.csv",
    index=False
)

best_model_name = results_df.iloc[0]["Model"]

best_model = best_models[best_model_name]

print("\n========== BEST MODEL SELECTION ==========")

print("Selected Model:", best_model_name)

print(
    "Selection Metric: Lowest GroupKFold CV MAE"
)


best_predictions = best_model.predict(X_test)

test_results = pd.DataFrame({

    "Composition": groups_test.values,

    "Actual": y_test.values,

    "Predicted": best_predictions

})

test_results["Absolute Error"] = np.abs(
    test_results["Actual"] -
    test_results["Predicted"]
)

test_results["Residual"] = (
    test_results["Actual"] -
    test_results["Predicted"]
)

test_results.to_csv(
    RESULTS_DIR / "step5_candidate_predictions.csv",
    index=False
)


print("\n========== BAND GAP RANGE VALIDATION ==========")

bins = [
    -np.inf,
    -1e-12,
    1e-12,
    1,
    3,
    5,
    8,
    np.inf
]

labels = [
    "Negative",
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

test_results["Band Gap Group"] = pd.cut(
    test_results["Actual"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

group_results = []

for group_name, group_df in test_results.groupby(
    "Band Gap Group",
    observed=False
):

    if len(group_df) == 0:
        continue

    actual = group_df["Actual"]

    predicted = group_df["Predicted"]

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = (
        r2_score(actual, predicted)
        if actual.nunique() > 1
        else np.nan
    )

    group_results.append({

        "Band Gap Group": str(group_name),

        "Samples": len(group_df),

        "MAE": mae,

        "RMSE": rmse,

        "R2 Score": r2

    })

group_results_df = pd.DataFrame(
    group_results
)

print(
    group_results_df.to_string(index=False)
)

group_results_df.to_csv(
    RESULTS_DIR / "improved_bandgap_group_results.csv",
    index=False
)

candidate_path = (
    RESULTS_DIR /
    "best_bandgap_model_candidate.pkl"
)

joblib.dump(
    best_model,
    candidate_path
)

print("\nCandidate Model Saved:", candidate_path)


test_mae = mean_absolute_error(
    y_test,
    best_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

test_r2 = r2_score(
    y_test,
    best_predictions
)

candidate_metadata = {

    "step": "Step 5 - Hyperparameter Tuning",

    "selected_model": best_model_name,

    "model_path": str(candidate_path),

    "target_column": TARGET_COLUMN,

    "group_column": GROUP_COLUMN,

    "feature_columns": list(feature_columns),

    "feature_count": len(feature_columns),

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "training_unique_compositions": int(
        groups_train.nunique()
    ),

    "testing_unique_compositions": int(
        groups_test.nunique()
    ),

    "overlapping_compositions": len(overlap),

    "best_cv_mae": float(
        results_df.iloc[0]["Best CV MAE"]
    ),

    "test_metrics": {

        "MAE": float(test_mae),

        "RMSE": float(test_rmse),

        "R2 Score": float(test_r2)
    },

    "random_state": RANDOM_STATE,

    "test_size": TEST_SIZE,

    "cv_strategy": "GroupKFold",

    "completed_at": datetime.now().isoformat()
}

with open(
    RESULTS_DIR / "step5_candidate_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        candidate_metadata,
        file,
        indent=4
    )


audit = {

    "step": "Step 5 - Hyperparameter Tuning",

    "status": "SUCCESS",

    "dataset_shape": list(df.shape),

    "feature_count": len(feature_columns),

    "training_samples": len(X_train),

    "testing_samples": len(X_test),

    "overlapping_compositions": len(overlap),

    "cv_strategy": "GroupKFold",

    "cv_splits": N_SPLITS,

    "random_search_iterations": N_ITER,

    "models_evaluated": list(models.keys()),

    "selected_model": best_model_name,

    "test_metrics": {

        "MAE": float(test_mae),

        "RMSE": float(test_rmse),

        "R2 Score": float(test_r2)
    },

    "output_files": [

        "best_bandgap_model_candidate.pkl",

        "step5_candidate_metadata.json",

        "improved_model_comparison.csv",

        "step5_search_details.csv",

        "step5_candidate_predictions.csv",

        "improved_bandgap_group_results.csv",

        "step5_training_audit.json"
    ],

    "completed_at": datetime.now().isoformat()
}

with open(
    RESULTS_DIR / "step5_training_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )


print("\n========== STEP 5 OUTPUT VERIFICATION ==========")

required_files = [

    "best_bandgap_model_candidate.pkl",

    "step5_candidate_metadata.json",

    "improved_model_comparison.csv",

    "step5_search_details.csv",

    "step5_candidate_predictions.csv",

    "improved_bandgap_group_results.csv",

    "step5_training_audit.json"
]

all_saved = True

for filename in required_files:

    file_path = RESULTS_DIR / filename

    if (
        file_path.exists()
        and file_path.stat().st_size > 0
    ):

        print("[OK]", filename)

    else:

        print("[MISSING]", filename)

        all_saved = False


print("\n==========================================")

print("SELECTED MODEL:", best_model_name)

print("TEST MAE:", test_mae)

print("TEST RMSE:", test_rmse)

print("TEST R2:", test_r2)

print("OVERLAPPING COMPOSITIONS:", len(overlap))

if all_saved and len(overlap) == 0:

    print("\nSTEP 5 COMPLETED SUCCESSFULLY!")

else:

    print("\nSTEP 5 OUTPUT VERIFICATION FAILED!")

print("==========================================")