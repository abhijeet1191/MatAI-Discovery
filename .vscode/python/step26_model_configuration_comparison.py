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


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "Original Extra Trees":
        RESULTS_DIR / "best_extra_trees_model.pkl",

    "Step 20 General Model":
        RESULTS_DIR / "step20_general_model_candidate.pkl"
}


print("\n================================================")
print("STEP 26 - MODEL CONFIGURATION COMPARISON")
print("================================================")


# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\n========== LOADING DATASET ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(DATA_PATH)

required_columns = [
    "composition",
    "reduced_formula",
    "gap expt"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

X = df.drop(
    columns=["composition", "reduced_formula", "gap expt"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

if y.isna().any():
    raise ValueError("Target column contains missing values.")

if not np.isfinite(y).all():
    raise ValueError("Target column contains infinite values.")

if X.shape[1] == 0:
    raise ValueError("No valid input features found.")

print("Dataset Shape:", df.shape)
print("Features:", X.shape[1])
print("Samples:", len(X))
print("Unique Compositions:", df["composition"].nunique())


# =====================================================
# 3. DATA SPLIT
# =====================================================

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


# =====================================================
# 4. LOAD MODEL CONFIGURATIONS
# =====================================================

print("\n========== LOADING MODEL CONFIGURATIONS ==========")

models = {}

for name, path in MODEL_PATHS.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}"
        )

    saved_model = joblib.load(path)

    models[name] = clone(saved_model)

    print(f"[OK] {name}: configuration loaded.")


# =====================================================
# 5. MODEL CONFIGURATION CHECK
# =====================================================

print("\n========== MODEL CONFIGURATION CHECK ==========")


def parameter_values_match(value1, value2):

    # Handle NaN values correctly
    if value1 is value2:
        return True

    try:
        nan1 = pd.isna(value1)
        nan2 = pd.isna(value2)

        if isinstance(nan1, (bool, np.bool_)) and isinstance(
            nan2, (bool, np.bool_)
        ):
            if nan1 and nan2:
                return True

    except (TypeError, ValueError):
        pass

    try:
        result = value1 == value2

        if isinstance(result, (bool, np.bool_)):
            return bool(result)

        return bool(np.all(result))

    except (TypeError, ValueError):
        return False


def compare_parameters(model1, model2):

    params1 = model1.get_params(deep=False)
    params2 = model2.get_params(deep=False)

    if params1.keys() != params2.keys():
        return False

    for key in params1:

        if not parameter_values_match(
            params1[key],
            params2[key]
        ):
            return False

    return True


for name, model in models.items():

    print(f"\n{name}")

    for key, value in model.get_params(deep=True).items():
        print(f"{key}: {value}")


original_model = models["Original Extra Trees"]
general_model = models["Step 20 General Model"]


# Check imputer configuration

original_imputer = original_model.named_steps["imputer"]
general_imputer = general_model.named_steps["imputer"]

imputer_match = compare_parameters(
    original_imputer,
    general_imputer
)


# Check estimator configuration

original_estimator = original_model.named_steps["model"]
general_estimator = general_model.named_steps["model"]

estimator_match = compare_parameters(
    original_estimator,
    general_estimator
)


configurations_match = (
    imputer_match and estimator_match
)

print("\n========== CONFIGURATION AUDIT ==========")

print("Imputer Parameters Match:", imputer_match)
print("Estimator Parameters Match:", estimator_match)

print(
    "Configurations Identical:",
    configurations_match
)


# =====================================================
# 6. MODEL TRAINING AND EVALUATION
# =====================================================

print("\n========== MODEL TRAINING AND EVALUATION ==========")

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
    RESULTS_DIR / "step26_overall_comparison.csv",
    index=False
)


# =====================================================
# 7. PREDICTION DIFFERENCE ANALYSIS
# =====================================================

print("\n========== PREDICTION DIFFERENCE ANALYSIS ==========")

model_names = list(predictions.keys())

pred1 = predictions[model_names[0]]
pred2 = predictions[model_names[1]]

prediction_difference = np.abs(pred1 - pred2)

mean_difference = np.mean(prediction_difference)
maximum_difference = np.max(prediction_difference)

predictions_identical = np.allclose(
    pred1,
    pred2,
    rtol=1e-5,
    atol=1e-8
)

print("Mean Absolute Prediction Difference:", mean_difference)
print("Maximum Prediction Difference:", maximum_difference)
print("Predictions Identical:", predictions_identical)


# =====================================================
# 8. GROUP-WISE PERFORMANCE
# =====================================================

print("\n========== GROUP-WISE PERFORMANCE ==========")

groups = {
    "Zero": y_test == 0,

    "0-1 eV": (
        (y_test > 0) &
        (y_test <= 1)
    ),

    "1-3 eV": (
        (y_test > 1) &
        (y_test < 3)
    ),

    "3-5 eV": (
        (y_test >= 3) &
        (y_test <= 5)
    ),

    "5-8 eV": (
        (y_test > 5) &
        (y_test <= 8)
    ),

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
            mean_squared_error(
                actual,
                predicted
            )
        )

        if len(actual) >= 2 and actual.nunique() > 1:
            r2 = r2_score(actual, predicted)
        else:
            r2 = np.nan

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
    RESULTS_DIR / "step26_groupwise_comparison.csv",
    index=False
)


# =====================================================
# 9. SAVE TEST PREDICTIONS
# =====================================================

print("\n========== SAVING TEST PREDICTIONS ==========")

prediction_df = pd.DataFrame({
    "Composition": df.loc[
        y_test.index,
        "composition"
    ],

    "Actual Band Gap": y_test
})

for name, pred in predictions.items():
    prediction_df[name] = pred

prediction_df.to_csv(
    RESULTS_DIR / "step26_test_predictions.csv",
    index=False
)


# =====================================================
# 10. FINAL SUMMARY
# =====================================================

best_model_name = results_df.sort_values(
    by="MAE",
    ascending=True
).iloc[0]["Model"]

print("\n========== STEP 26 COMPARISON SUMMARY ==========")

print("Lowest Test MAE:", best_model_name)

print("\nModel Configuration:")
print("Imputer Match:", imputer_match)
print("Estimator Match:", estimator_match)
print("Configurations Identical:", configurations_match)

print("\nData Distribution:")
print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))

print("\nPrediction Analysis:")
print("Mean Absolute Difference:", mean_difference)
print("Maximum Difference:", maximum_difference)
print("Predictions Identical:", predictions_identical)

print("\nOriginal Saved Models Overwritten: NO")

print("\n========== OUTPUT FILES ==========")

print("1. step26_overall_comparison.csv")
print("2. step26_groupwise_comparison.csv")
print("3. step26_test_predictions.csv")

print("\n================================================")
print("STEP 26 COMPLETED SUCCESSFULLY")
print("================================================")