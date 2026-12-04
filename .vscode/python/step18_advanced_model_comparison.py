import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_validate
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


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

train_mask = y_train >= THRESHOLD
test_mask = y_test >= THRESHOLD

X_high_train = X_train.loc[train_mask]
y_high_train = y_train.loc[train_mask]

X_high_test = X_test.loc[test_mask]
y_high_test = y_test.loc[test_mask]

print("\n========== DATA DISTRIBUTION ==========")

print("All Training Samples:", len(X_train))
print("High Gap Training Samples:", len(X_high_train))
print("High Gap Testing Samples:", len(X_high_test))

if len(X_high_train) < 50 or len(X_high_test) < 10:
    raise ValueError("Insufficient high band-gap samples.")


print("\nLoading original Extra Trees...")

original_model = joblib.load(OLD_MODEL_PATH)


models = {

    "Specialized Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "Specialized Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_features=1.0,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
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
        random_state=42,
        n_jobs=-1
    )

except ImportError:

    print("\nXGBoost is not installed. Skipping XGBoost.")


def evaluate(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "Samples": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    }

results = []
predictions = {}


print("\n========== ORIGINAL MODEL ==========")

original_predictions = original_model.predict(X_high_test)

predictions["Original Extra Trees"] = original_predictions

results.append(
    evaluate(
        "Original Extra Trees",
        y_high_test,
        original_predictions
    )
)


print("\n========== SPECIALIZED MODEL VALIDATION ==========")

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = []
trained_models = {}

for name, estimator in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", estimator)
    ])

    scores = cross_validate(
        pipeline,
        X_high_train,
        y_high_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1
    )

    cv_mae = -scores["test_MAE"].mean()
    cv_rmse = -scores["test_RMSE"].mean()
    cv_r2 = scores["test_R2"].mean()

    print("CV MAE:", cv_mae)
    print("CV RMSE:", cv_rmse)
    print("CV R2:", cv_r2)

    cv_results.append({
        "Model": name,
        "CV MAE": cv_mae,
        "CV RMSE": cv_rmse,
        "CV R2": cv_r2
    })


    pipeline.fit(X_high_train, y_high_train)

    pred = pipeline.predict(X_high_test)

    predictions[name] = pred

    results.append(
        evaluate(name, y_high_test, pred)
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
    RESULTS_DIR / "step19_advanced_model_comparison.csv",
    index=False
)

cv_df = pd.DataFrame(cv_results)

cv_df = cv_df.sort_values(
    "CV MAE",
    ascending=True
)

print("\n========== CROSS VALIDATION RESULTS ==========")

print(cv_df.to_string(index=False))

cv_df.to_csv(
    RESULTS_DIR / "step19_highgap_cv_results.csv",
    index=False
)


prediction_df = pd.DataFrame({

    "Composition": df.loc[
        X_high_test.index, "composition"
    ].to_numpy(),

    "Actual Band Gap": y_high_test.to_numpy()

})

for name, pred in predictions.items():

    prediction_df[name] = pred

prediction_df.to_csv(
    RESULTS_DIR / "step19_highgap_predictions.csv",
    index=False
)


best_cv_name = cv_df.iloc[0]["Model"]

best_candidate = trained_models[best_cv_name]

joblib.dump(
    best_candidate,
    RESULTS_DIR / "step19_best_specialized_candidate.pkl"
)

print("\nBest Specialized Model by CV MAE:", best_cv_name)

print("\nSTEP 19 COMPLETED SUCCESSFULLY!")

print("All results saved in results folder.")
print("Original model was not overwritten.")