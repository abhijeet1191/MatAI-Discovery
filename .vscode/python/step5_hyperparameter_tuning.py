import os
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    KFold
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

from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)


X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)

X = X.dropna(axis=1, how="all")

print("Input Shape:", X.shape)
print("Target Shape:", y.shape)
print("Total Samples:", len(df))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


models = {

    "Random Forest": {

        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                random_state=42,
                n_jobs=1
            ))
        ]),

        "params": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [10, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0]
        }
    },


    "Extra Trees": {

        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(
                random_state=42,
                n_jobs=1
            ))
        ]),

        "params": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [10, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0]
        }
    },


    "XGBoost": {

        "pipeline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                random_state=42,
                objective="reg:squarederror",
                n_jobs=1,
                verbosity=0
            ))
        ]),

        "params": {
            "model__n_estimators": [300, 500, 700],
            "model__max_depth": randint(3, 9),
            "model__learning_rate": [0.03, 0.05, 0.08],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [0.5, 1, 3]
        }
    }

}

results = []
best_models = {}

for model_name, config in models.items():

    print("\n====================================")
    print("TUNING:", model_name)
    print("====================================")

    search = RandomizedSearchCV(

        estimator=config["pipeline"],

        param_distributions=config["params"],

        n_iter=12,

        scoring="neg_mean_absolute_error",

        cv=cv,

        random_state=42,

        n_jobs=-1,

        verbose=1,

        refit=True
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    best_models[model_name] = best_model

    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nBest Parameters:")
    print(search.best_params_)

    print("\nBest CV MAE:", -search.best_score_)

    print("\nTest MAE:", mae)
    print("Test RMSE:", rmse)
    print("Test R2:", r2)

    results.append({

        "Model": model_name,

        "Best CV MAE": -search.best_score_,

        "Test MAE": mae,

        "Test RMSE": rmse,

        "Test R2": r2,

        "Best Parameters": str(search.best_params_)

    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Best CV MAE",
    ascending=True
)

print("\n========== OPTIMIZED MODEL COMPARISON ==========")

print(
    results_df[
        [
            "Model",
            "Best CV MAE",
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

best_model_name = results_df.iloc[0]["Model"]

best_model = best_models[best_model_name]

print("\nSelected Model:", best_model_name)


print("\n========== HIGH BAND GAP VALIDATION ==========")

test_results = pd.DataFrame({

    "Actual": y_test,

    "Predicted": best_model.predict(X_test)

})

test_results["Absolute Error"] = abs(
    test_results["Actual"] -
    test_results["Predicted"]
)

bins = [-0.001, 0, 1, 3, 5, 8, np.inf]

labels = [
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
    labels=labels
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
        mean_squared_error(actual, predicted)
    )

    r2 = (
        r2_score(actual, predicted)
        if actual.nunique() > 1
        else np.nan
    )

    group_results.append({

        "Band Gap Group": group_name,

        "Samples": len(group_df),

        "MAE": mae,

        "RMSE": rmse,

        "R2 Score": r2

    })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "improved_bandgap_group_results.csv",
    index=False
)


candidate_path = (
    RESULTS_DIR / "best_bandgap_model_candidate.pkl"
)

joblib.dump(
    best_model,
    candidate_path
)

print("\n====================================")
print("MODEL IMPROVEMENT COMPLETED")
print("====================================")

print("Best Model:", best_model_name)

print("Candidate Model Saved:", candidate_path)

print("All Samples Preserved:", len(df))

print("Results saved in results folder.")