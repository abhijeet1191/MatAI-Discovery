import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

OLD_MODEL_PATH = RESULTS_DIR / "best_extra_trees_model.pkl"

RESULTS_DIR.mkdir(exist_ok=True)

THRESHOLD = 3.0
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_SPLITS = 5


print("\n================================================")
print("STEP 18 - GROUP-AWARE ADVANCED HIGH GAP MODEL")
print("================================================")

print("\nChecking Required Files...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not OLD_MODEL_PATH.exists():
    raise FileNotFoundError(f"Original model not found: {OLD_MODEL_PATH}")

print("[OK] matai_features.csv")
print("[OK] best_extra_trees_model.pkl")

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

required_columns = [
    "gap expt",
    "composition",
    "reduced_formula"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=["gap expt", "reduced_formula"]
).copy()

df["reduced_formula"] = (
    df["reduced_formula"].astype(str).str.strip()
)

df = df[df["reduced_formula"] != ""]

df = df.reset_index(drop=True)

print("\n========== DATA VALIDATION ==========")

print("Final Dataset Shape:", df.shape)
print("Total Samples:", len(df))
print("Unique Compositions:", df["reduced_formula"].nunique())

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
).copy()

y = df["gap expt"].copy()

groups = df["reduced_formula"].copy()

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace([np.inf, -np.inf], np.nan)

all_empty = X.columns[X.isna().all()].tolist()

if all_empty:
    X = X.drop(columns=all_empty)

constant_features = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

if constant_features:
    X = X.drop(columns=constant_features)

if X.shape[1] == 0:
    raise ValueError("No usable input features found.")

feature_columns = X.columns.tolist()

print("\n========== FEATURE VALIDATION ==========")

print("Input Features:", len(feature_columns))
print("All-Empty Features Removed:", len(all_empty))
print("Constant Features Removed:", len(constant_features))

print("Target Samples:", len(y))
print("Unique Groups:", groups.nunique())

print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

groups_train = groups.iloc[train_idx]
groups_test = groups.iloc[test_idx]

overlap = set(groups_train) & set(groups_test)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("Training Unique Groups:", groups_train.nunique())
print("Testing Unique Groups:", groups_test.nunique())

print("Overlapping Groups:", len(overlap))

if overlap:
    raise ValueError("Group leakage detected!")

print("Group Separation: PASSED")

print("\n========== HIGH BAND GAP DATA ==========")

train_mask = y_train >= THRESHOLD
test_mask = y_test >= THRESHOLD

X_high_train = X_train.loc[train_mask]
y_high_train = y_train.loc[train_mask]

X_high_test = X_test.loc[test_mask]
y_high_test = y_test.loc[test_mask]

groups_high_train = groups_train.loc[train_mask]
groups_high_test = groups_test.loc[test_mask]

print("Threshold:", THRESHOLD, "eV")

print("High Gap Training Samples:", len(X_high_train))
print("High Gap Testing Samples:", len(X_high_test))

print("High Gap Training Groups:", groups_high_train.nunique())
print("High Gap Testing Groups:", groups_high_test.nunique())

high_overlap = (
    set(groups_high_train) &
    set(groups_high_test)
)

print("High Gap Overlapping Groups:", len(high_overlap))

if high_overlap:
    raise ValueError("High gap group leakage detected!")

if len(X_high_train) < 50 or len(X_high_test) < 10:
    raise ValueError(
        "Insufficient high band-gap samples for reliable evaluation."
    )

if groups_high_train.nunique() < 2:
    raise ValueError("Not enough training groups for GroupKFold.")


print("\nLoading Original Extra Trees Model...")

original_model = joblib.load(OLD_MODEL_PATH)

expected_features = getattr(
    original_model,
    "n_features_in_",
    None
)

if expected_features is None and hasattr(original_model, "named_steps"):
    expected_features = getattr(
        original_model.named_steps["model"],
        "n_features_in_",
        None
    )

if expected_features is not None:
    if expected_features != len(feature_columns):
        raise ValueError(
            f"Feature mismatch! Model expects {expected_features}, "
            f"but dataset has {len(feature_columns)}."
        )

print("Original Model Loaded Successfully")
print("Feature Compatibility: PASSED")

models = {

    "Specialized Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=1
    ),

    "Specialized Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=1
    )
}


try:

    from xgboost import XGBRegressor

    models["Specialized XGBoost"] = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    print("\nXGBoost Available: YES")

except ImportError:

    print("\nXGBoost Not Installed: Skipping XGBoost")

n_splits = min(
    N_SPLITS,
    groups_high_train.nunique()
)

cv = GroupKFold(n_splits=n_splits)

print("\n========== GROUP K-FOLD SETUP ==========")

print("Number of Folds:", n_splits)
print("Validation Strategy: GroupKFold")
print("Training Groups:", groups_high_train.nunique())

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n", name)

    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2 Score:", round(r2, 6))

    return {
        "Model": name,
        "Samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

print("\n========== ORIGINAL MODEL EVALUATION ==========")

original_predictions = original_model.predict(
    X_high_test
)

results = []

results.append(
    evaluate_model(
        "Original Extra Trees",
        y_high_test,
        original_predictions
    )
)

predictions = {
    "Original Extra Trees": original_predictions
}

print("\n========== SPECIALIZED MODEL GROUP CV ==========")

cv_results = []

trained_models = {}

for name, estimator in models.items():

    print("\n======================================")
    print("Evaluating:", name)
    print("======================================")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator)
    ])

    scores = cross_validate(
        pipeline,
        X_high_train,
        y_high_train,
        groups=groups_high_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1,
        return_train_score=False,
        error_score="raise"
    )

    cv_mae = -scores["test_MAE"].mean()
    cv_mae_std = scores["test_MAE"].std()

    cv_rmse = -scores["test_RMSE"].mean()
    cv_r2 = scores["test_R2"].mean()

    print("CV MAE:", round(cv_mae, 6))
    print("CV MAE Std:", round(cv_mae_std, 6))
    print("CV RMSE:", round(cv_rmse, 6))
    print("CV R2:", round(cv_r2, 6))

    cv_results.append({

        "Model": name,
        "CV MAE": cv_mae,
        "CV MAE Std": cv_mae_std,
        "CV RMSE": cv_rmse,
        "CV R2": cv_r2

    })


    pipeline.fit(
        X_high_train,
        y_high_train
    )

    pred = pipeline.predict(X_high_test)

    predictions[name] = pred

    results.append(
        evaluate_model(
            name,
            y_high_test,
            pred
        )
    )

    trained_models[name] = pipeline


comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    "MAE",
    ascending=True
)

print("\n========== FINAL HIGH GAP COMPARISON ==========")

print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    RESULTS_DIR / "step18_advanced_model_comparison.csv",
    index=False
)

cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values(
    "CV MAE",
    ascending=True
)

print("\n========== GROUP CV RESULTS ==========")

print(cv_df.to_string(index=False))

cv_df.to_csv(
    RESULTS_DIR / "step18_highgap_cv_results.csv",
    index=False
)

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_high_test.index,
        "composition"
    ].to_numpy(),

    "Reduced Formula": groups_high_test.to_numpy(),

    "Actual Band Gap": y_high_test.to_numpy()

})

for name, pred in predictions.items():

    prediction_df[name] = pred

prediction_df.to_csv(
    RESULTS_DIR / "step18_highgap_predictions.csv",
    index=False
)

best_cv_name = cv_df.iloc[0]["Model"]

best_candidate = trained_models[best_cv_name]

candidate_path = (
    RESULTS_DIR / "step18_best_specialized_candidate.pkl"
)

joblib.dump(
    best_candidate,
    candidate_path
)


print("\n========== BEST SPECIALIZED MODEL ==========")

print("Best Model:", best_cv_name)
print("Selection Metric: Lowest GroupKFold CV MAE")

print("Saved:", candidate_path.name)

metadata = {

    "step": 19,

    "best_model": best_cv_name,

    "selection_metric": "Lowest GroupKFold CV MAE",

    "threshold_eV": THRESHOLD,

    "feature_count": len(feature_columns),

    "feature_columns": feature_columns,

    "training_samples": len(X_high_train),

    "testing_samples": len(X_high_test),

    "training_groups": int(groups_high_train.nunique()),

    "testing_groups": int(groups_high_test.nunique()),

    "overlapping_groups": len(high_overlap),

    "cv_folds": n_splits,

    "cv_mae": float(cv_df.iloc[0]["CV MAE"]),

    "candidate_path": candidate_path.name

}

with open(
    RESULTS_DIR / "step18_model_metadata.json",
    "w"
) as f:

    json.dump(metadata, f, indent=4)

audit_files = [

    "step18_advanced_model_comparison.csv",

    "step18_highgap_cv_results.csv",

    "step18_highgap_predictions.csv",

    "step18_best_specialized_candidate.pkl",

    "step18_model_metadata.json"

]

print("\n========== STEP 18 OUTPUT VERIFICATION ==========")

for filename in audit_files:

    path = RESULTS_DIR / filename

    if path.exists() and path.stat().st_size > 0:
        print("[OK]", filename)
    else:
        raise FileNotFoundError(
            f"Output file missing or empty: {filename}"
        )


print("\n================================================")
print("STEP 18 - FINAL SUMMARY")
print("================================================")

print("Total Dataset Samples:", len(df))

print("Features:", len(feature_columns))

print("High Gap Training Samples:", len(X_high_train))

print("High Gap Testing Samples:", len(X_high_test))

print("Overlapping Groups:", len(high_overlap))

print("\nMODEL COMPARISON:")

print(
    comparison_df[
        ["Model", "Samples", "MAE", "RMSE", "R2 Score"]
    ].to_string(index=False)
)

print("\nBest Specialized Model:", best_cv_name)

print("\nOriginal Model Preserved: YES")

print("\nSTEP 18 COMPLETED SUCCESSFULLY!")
print("================================================")