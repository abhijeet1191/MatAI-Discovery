import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

MODEL_PATHS = {
    "Original Extra Trees": (
        RESULTS_DIR / "best_extra_trees_model.pkl"
    ),
    "Step 21 General Model": (
        RESULTS_DIR / "step21_general_model_candidate.pkl"
    )
}


print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["composition", "reduced_formula", "gap expt"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

print("Dataset Shape:", df.shape)
print("Features:", X.shape[1])
print("Samples:", len(X))


y_class = (y >= 3.0).astype(int)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y_class
)

y_temp_class = (y_temp >= 3.0).astype(int)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_class
)

print("\n========== DATA DISTRIBUTION ==========")

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


print("\n========== LOADING MODEL CONFIGURATIONS ==========")

models = {}

for name, path in MODEL_PATHS.items():

    if not path.exists():
        raise FileNotFoundError(path)

    saved_model = joblib.load(path)

    models[name] = clone(saved_model)

    print(name, "configuration loaded.")

print("\n========== MODEL CONFIGURATION CHECK ==========")

for name, model in models.items():

    print(f"\n{name}")

    params = model.get_params(deep=True)

    for key, value in params.items():
        print(f"{key}: {value}")


original_model = models["Original Extra Trees"]
general_model = models["Step 21 General Model"]

original_imputer = original_model.named_steps["imputer"]
general_imputer = general_model.named_steps["imputer"]

original_estimator = original_model.named_steps["model"]
general_estimator = general_model.named_steps["model"]

imputer_match = (
    original_imputer.strategy == general_imputer.strategy
    and str(original_imputer.missing_values)
    == str(general_imputer.missing_values)
)

estimator_match = (
    original_estimator.get_params()
    == general_estimator.get_params()
)

print("\nImputer Parameters Match:", imputer_match)
print("Estimator Parameters Match:", estimator_match)

print(
    "Configurations Identical:",
    imputer_match and estimator_match
)

print("\nImputer Parameters Match:", imputer_match)
print("Estimator Parameters Match:", estimator_match)

print(
    "Configurations Identical:",
    imputer_match and estimator_match
)

results = []
predictions = {}

for name, model in models.items():

    print(f"\nTraining: {name}")

    model.fit(X_train, y_train)

    print("Training completed.")

    pred = model.predict(X_test)
    predictions[name] = pred

    mae = mean_absolute_error(y_test, pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, pred)
    )

    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)


results_df = pd.DataFrame(results)

print("\n========== OVERALL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "step27_overall_comparison.csv",
    index=False
)


print("\n========== GROUP-WISE PERFORMANCE ==========")

groups = {
    "Zero": y_test == 0,
    "0-1 eV": (y_test > 0) & (y_test <= 1),
    "1-3 eV": (y_test > 1) & (y_test < 3),
    "3-5 eV": (y_test >= 3) & (y_test <= 5),
    "5-8 eV": (y_test > 5) & (y_test <= 8),
    "Above 8 eV": y_test > 8
}

group_results = []

for group_name, mask in groups.items():

    actual = y_test.loc[mask]

    if len(actual) == 0:
        continue

    for model_name, pred in predictions.items():

        predicted = pd.Series(
            pred,
            index=y_test.index
        ).loc[mask]

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = (
            r2_score(actual, predicted)
            if len(actual) >= 2
            and actual.nunique() > 1
            else np.nan
        )

        group_results.append({
            "Band Gap Group": group_name,
            "Model": model_name,
            "Samples": len(actual),
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })

group_df = pd.DataFrame(group_results)

print(group_df.to_string(index=False))

group_df.to_csv(
    RESULTS_DIR / "step27_groupwise_comparison.csv",
    index=False
)


prediction_df = pd.DataFrame({
    "Composition": df.loc[y_test.index, "composition"],
    "Actual Band Gap": y_test
})

for name, pred in predictions.items():

    prediction_df[name] = pred

prediction_df.to_csv(
    RESULTS_DIR / "step27_test_predictions.csv",
    index=False
)


best_model_name = results_df.sort_values(
    by="MAE",
    ascending=True
).iloc[0]["Model"]

print("\n========== COMPARISON SUMMARY ==========")

print("Lowest Test MAE:", best_model_name)

print("\nAll models used:")
print("Same training samples:", len(X_train))
print("Same test samples:", len(X_test))
print("Same random state: 42")

print("\nSTEP 27 COMPLETED SUCCESSFULLY!")

print("Results saved:")
print("1. step27_overall_comparison.csv")
print("2. step27_groupwise_comparison.csv")
print("3. step27_test_predictions.csv")

print("\nNo existing model was overwritten.")