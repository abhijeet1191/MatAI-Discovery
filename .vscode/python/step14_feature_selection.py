import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = RESULTS_DIR / "best_feature_selection_candidate.pkl"


print("=" * 60)
print("STEP 14 - GROUP-AWARE FEATURE SELECTION")
print("=" * 60)

class TopKFeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=50, random_state=42):

        self.k = k
        self.random_state = random_state

    def fit(self, X, y):

        X = np.asarray(X)

        if self.k > X.shape[1]:

            raise ValueError(
                f"Requested {self.k} features, "
                f"but only {X.shape[1]} are available."
            )

        selector_model = ExtraTreesRegressor(
            n_estimators=200,
            random_state=self.random_state,
            n_jobs=1
        )

        selector_model.fit(X, y)

        self.importances_ = selector_model.feature_importances_

        self.selected_indices_ = np.argsort(
            self.importances_
        )[::-1][:self.k]

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        X = np.asarray(X)

        return X[:, self.selected_indices_]

print("\nChecking Required Files...")

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

print("[OK] matai_features.csv")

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

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_mask = (
    df["gap expt"].notna()
    & df["composition"].notna()
    & df["reduced_formula"].notna()
)

removed_rows = len(df) - valid_mask.sum()

df = df.loc[valid_mask].reset_index(drop=True)

print("\n========== DATA VALIDATION ==========")

print("Removed Invalid Rows:", removed_rows)

print("Final Dataset Shape:", df.shape)

print("Total Samples:", len(df))

print(
    "Unique Compositions:",
    df["reduced_formula"].nunique()
)

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

y = df["gap expt"]

groups = df["reduced_formula"].astype(str)

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

all_empty_columns = X.columns[
    X.isna().all()
].tolist()

if all_empty_columns:

    X = X.drop(
        columns=all_empty_columns
    )

constant_columns = X.columns[
    X.nunique(dropna=True) <= 1
].tolist()

if constant_columns:

    X = X.drop(
        columns=constant_columns
    )


feature_names = X.columns.tolist()

print("\n========== FEATURE VALIDATION ==========")

print("Input Features:", X.shape[1])

print("Total Samples:", len(X))

print("Target Samples:", len(y))

print("Unique Groups:", groups.nunique())

print("All-Empty Features Removed:", len(all_empty_columns))

print("Constant Features Removed:", len(constant_columns))

if X.shape[1] < 50:

    raise ValueError(
        "At least 50 valid features are required for this experiment."
    )

print("\n========== GROUP-AWARE TRAIN TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]

X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]

y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]

test_groups = groups.iloc[test_idx]

overlap = set(train_groups).intersection(
    set(test_groups)
)

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Training Unique Compositions:", train_groups.nunique())

print("Testing Unique Compositions:", test_groups.nunique())

print("Overlapping Compositions:", len(overlap))

if overlap:

    raise ValueError(
        "Composition leakage detected in train-test split!"
    )

print("Group Separation: PASSED")


N_SPLITS = 5

cv = GroupKFold(
    n_splits=N_SPLITS
)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "R2": "r2"
}

print("\n========== GROUP K-FOLD SETUP ==========")

print("Number of Folds:", N_SPLITS)

print("Validation Strategy: GroupKFold")

print("Training Groups:", train_groups.nunique())


experiments = {

    "All Features": None,

    "Top 50 Features": 50,

    "Top 30 Features": 30

}

results = []

saved_models = {}

experiment_predictions = {}


for experiment_name, k in experiments.items():

    print("\n" + "=" * 50)

    print("EXPERIMENT:", experiment_name)

    print("=" * 50)


    steps = [

        (
            "imputer",
            SimpleImputer(strategy="median")
        )

    ]


    if k is not None:

        steps.append(

            (
                "selector",

                TopKFeatureSelector(
                    k=k,
                    random_state=42
                )

            )

        )


    steps.append(

        (
            "model",

            ExtraTreesRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=1
            )

        )

    )


    pipeline = Pipeline(steps)

    print("\nRunning GroupKFold Cross Validation...")

    cv_results = cross_validate(

        pipeline,

        X_train,

        y_train,

        groups=train_groups,

        cv=cv,

        scoring=scoring,

        n_jobs=-1,

        return_train_score=False

    )


    fold_mae = -cv_results["test_MAE"]

    fold_rmse = np.sqrt(
        -cv_results["test_MSE"]
    )

    fold_r2 = cv_results["test_R2"]


    cv_mae = fold_mae.mean()

    cv_rmse = fold_rmse.mean()

    cv_r2 = fold_r2.mean()

    cv_mae_std = fold_mae.std()

    print("Fitting Final Experiment Pipeline...")

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(X_test)

    experiment_predictions[experiment_name] = predictions


    test_mae = mean_absolute_error(
        y_test,
        predictions
    )

    test_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    test_r2 = r2_score(
        y_test,
        predictions
    )


    results.append({

        "Experiment": experiment_name,

        "Features": (
            X.shape[1]
            if k is None
            else k
        ),

        "CV MAE": cv_mae,

        "CV MAE Std": cv_mae_std,

        "CV RMSE": cv_rmse,

        "CV R2": cv_r2,

        "Test MAE": test_mae,

        "Test RMSE": test_rmse,

        "Test R2": test_r2

    })


    saved_models[experiment_name] = pipeline


    print("\nCV MAE:", round(cv_mae, 6))

    print("CV MAE Std:", round(cv_mae_std, 6))

    print("CV RMSE:", round(cv_rmse, 6))

    print("CV R2:", round(cv_r2, 6))

    print("\nTest MAE:", round(test_mae, 6))

    print("Test RMSE:", round(test_rmse, 6))

    print("Test R2:", round(test_r2, 6))


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV MAE",
    ascending=True
).reset_index(drop=True)


print("\n========== FEATURE SELECTION COMPARISON ==========")

print(
    results_df.to_string(index=False)
)


results_df.to_csv(
    RESULTS_DIR / "feature_selection_comparison.csv",
    index=False
)

best_experiment = results_df.iloc[0]["Experiment"]

best_pipeline = saved_models[best_experiment]

print("\n========== BEST MODEL SELECTION ==========")

print("Selected Experiment:", best_experiment)

print("Selection Metric: Lowest GroupKFold CV MAE")


if best_experiment == "All Features":

    selected_features = feature_names

else:

    selector = best_pipeline.named_steps["selector"]

    selected_features = [

        feature_names[i]

        for i in selector.selected_indices_

    ]


selected_df = pd.DataFrame({

    "Selected Feature": selected_features,

    "Selection Rank": range(
        1,
        len(selected_features) + 1
    )

})


selected_df.to_csv(
    RESULTS_DIR / "selected_features_step14.csv",
    index=False
)


best_predictions = experiment_predictions[best_experiment]

prediction_df = pd.DataFrame({

    "Composition": df.iloc[test_idx]["composition"].values,

    "Reduced Formula": groups.iloc[test_idx].values,

    "Actual Band Gap": y_test.values,

    "Predicted Band Gap": best_predictions

})

prediction_df["Absolute Error"] = (

    prediction_df["Actual Band Gap"]

    - prediction_df["Predicted Band Gap"]

).abs()


prediction_df.to_csv(
    RESULTS_DIR / "step14_feature_selection_predictions.csv",
    index=False
)


joblib.dump(
    best_pipeline,
    MODEL_PATH
)

metadata = {

    "step": 14,

    "selected_experiment": best_experiment,

    "selection_metric": "Lowest GroupKFold CV MAE",

    "validation_strategy": "GroupShuffleSplit + GroupKFold",

    "total_samples": int(len(df)),

    "training_samples": int(len(X_train)),

    "testing_samples": int(len(X_test)),

    "original_features": int(len(feature_names)),

    "selected_features": int(len(selected_features)),

    "feature_names": feature_names,

    "selected_feature_names": selected_features,

    "cv_mae": float(results_df.iloc[0]["CV MAE"]),

    "test_mae": float(results_df.iloc[0]["Test MAE"]),

    "test_rmse": float(results_df.iloc[0]["Test RMSE"]),

    "test_r2": float(results_df.iloc[0]["Test R2"]),

    "overlapping_compositions": int(len(overlap)),

    "status": "SUCCESS"

}


with open(
    RESULTS_DIR / "step14_feature_selection_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


print("\n========== STEP 14 OUTPUT VERIFICATION ==========")

output_files = [

    "feature_selection_comparison.csv",

    "selected_features_step14.csv",

    "step14_feature_selection_predictions.csv",

    "best_feature_selection_candidate.pkl",

    "step14_feature_selection_metadata.json"

]


for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Output file missing: {filename}"
        )

print("\n" + "=" * 55)

print("STEP 14 - FINAL SUMMARY")

print("=" * 55)

print("Total Samples:", len(df))

print("Original Features:", len(feature_names))

print("Training Samples:", len(X_train))

print("Testing Samples:", len(X_test))

print("Overlapping Compositions:", len(overlap))

print("Best Experiment:", best_experiment)

print("Selected Features:", len(selected_features))

print("CV MAE:", round(results_df.iloc[0]["CV MAE"], 6))

print("Test MAE:", round(results_df.iloc[0]["Test MAE"], 6))

print("Test RMSE:", round(results_df.iloc[0]["Test RMSE"], 6))

print("Test R2:", round(results_df.iloc[0]["Test R2"], 6))

print("\nSTEP 14 COMPLETED SUCCESSFULLY!")

print("=" * 55)