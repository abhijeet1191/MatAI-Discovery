import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

OLD_MODEL_PATH = (
    BASE_DIR / "results" / "best_extra_trees_model.pkl"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

HIGH_GAP_THRESHOLD = 3.0


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== DATA DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


train_mask = y_train >= HIGH_GAP_THRESHOLD
test_mask = y_test >= HIGH_GAP_THRESHOLD

X_high_train = X_train.loc[train_mask]
y_high_train = y_train.loc[train_mask]

X_high_test = X_test.loc[test_mask]
y_high_test = y_test.loc[test_mask]

print("\n========== HIGH BAND GAP DATA ==========")

print("Threshold:", HIGH_GAP_THRESHOLD, "eV")

print("High Gap Training Samples:", len(X_high_train))
print("High Gap Testing Samples:", len(X_high_test))

if len(X_high_train) < 30 or len(X_high_test) < 10:
    raise ValueError(
        "Not enough high band-gap samples for this experiment."
    )


print("\nLoading original Extra Trees model...")

original_model = joblib.load(OLD_MODEL_PATH)


print("\nTraining Specialized High Band-Gap Model...")

specialized_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ))
])

specialized_model.fit(
    X_high_train,
    y_high_train
)

print("Specialized Model Training Completed!")


print("\nGenerating predictions...")

original_predictions = original_model.predict(X_high_test)

specialized_predictions = specialized_model.predict(X_high_test)


def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n{name}")

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    return {
        "Model": name,
        "Samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

print("\n========== HIGH BAND GAP MODEL COMPARISON ==========")

results = []

results.append(
    evaluate_model(
        "Original Extra Trees",
        y_high_test,
        original_predictions
    )
)

results.append(
    evaluate_model(
        "Specialized Extra Trees",
        y_high_test,
        specialized_predictions
    )
)


print("\n========== RANGE-WISE ERROR ANALYSIS ==========")

prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_high_test.index, "composition"
    ].to_numpy(),

    "Actual Band Gap": y_high_test.to_numpy(),

    "Original Prediction": original_predictions,

    "Specialized Prediction": specialized_predictions

})

prediction_df["Band Gap Group"] = pd.cut(
    prediction_df["Actual Band Gap"],
    bins=[3, 5, 8, np.inf],
    labels=["3-5 eV", "5-8 eV", "Above 8 eV"],
    include_lowest=True
)

range_results = []

for group, data in prediction_df.groupby(
    "Band Gap Group",
    observed=False
):

    if data.empty:
        continue

    for model_name, column in [
        ("Original Extra Trees", "Original Prediction"),
        ("Specialized Extra Trees", "Specialized Prediction")
    ]:

        range_results.append({

            "Band Gap Group": str(group),

            "Model": model_name,

            "Samples": len(data),

            "MAE": mean_absolute_error(
                data["Actual Band Gap"],
                data[column]
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    data["Actual Band Gap"],
                    data[column]
                )
            )

        })

range_df = pd.DataFrame(range_results)

print(range_df.to_string(index=False))


comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    RESULTS_DIR / "step18_high_bandgap_comparison.csv",
    index=False
)

range_df.to_csv(
    RESULTS_DIR / "step18_range_wise_results.csv",
    index=False
)

prediction_df.to_csv(
    RESULTS_DIR / "step18_high_bandgap_predictions.csv",
    index=False
)


joblib.dump(
    specialized_model,
    RESULTS_DIR / "high_bandgap_model_candidate.pkl"
)

print("\n====================================")
print("STEP 18 COMPLETED SUCCESSFULLY")
print("====================================")

print("Original model preserved.")
print("Specialized candidate saved separately.")
print("Results saved in results folder.")