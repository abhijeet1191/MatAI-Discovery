import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)



class TopKFeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=50, random_state=42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):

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

        return self

    def transform(self, X):

        return X[:, self.selected_indices_]


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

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

feature_names = X.columns.tolist()

print("Dataset Shape:", df.shape)
print("Input Features:", X.shape[1])
print("Total Samples:", len(df))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


experiments = {

    "All 132 Features": None,

    "Top 50 Features": 50,

    "Top 30 Features": 30

}


cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "R2": "r2"
}

results = []
saved_models = {}

for experiment_name, k in experiments.items():

    print("\n====================================")
    print("EXPERIMENT:", experiment_name)
    print("====================================")

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if k is not None:

        steps.append((
            "selector",
            TopKFeatureSelector(k=k)
        ))

    steps.append((
        "model",
        ExtraTreesRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=1
        )
    ))

    pipeline = Pipeline(steps)

    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    cv_mae = -cv_results["test_MAE"].mean()

    cv_rmse = np.sqrt(
        -cv_results["test_MSE"].mean()
    )

    cv_r2 = cv_results["test_R2"].mean()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    test_mae = mean_absolute_error(
        y_test,
        predictions
    )

    test_rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    test_r2 = r2_score(
        y_test,
        predictions
    )

    results.append({

        "Experiment": experiment_name,

        "Features": X.shape[1] if k is None else k,

        "CV MAE": cv_mae,

        "CV RMSE": cv_rmse,

        "CV R2": cv_r2,

        "Test MAE": test_mae,

        "Test RMSE": test_rmse,

        "Test R2": test_r2

    })

    saved_models[experiment_name] = pipeline

    print("CV MAE:", cv_mae)
    print("CV RMSE:", cv_rmse)
    print("CV R2:", cv_r2)

    print("\nTest MAE:", test_mae)
    print("Test RMSE:", test_rmse)
    print("Test R2:", test_r2)


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV MAE",
    ascending=True
)

print("\n========== FEATURE SELECTION COMPARISON ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS_DIR / "feature_selection_comparison.csv",
    index=False
)


best_experiment = results_df.iloc[0]["Experiment"]

best_pipeline = saved_models[best_experiment]

print("\nBest Experiment:", best_experiment)


if best_experiment == "All 132 Features":

    selected_features = feature_names

else:

    selector = best_pipeline.named_steps["selector"]

    selected_features = [
        feature_names[i]
        for i in selector.selected_indices_
    ]

selected_df = pd.DataFrame({
    "Selected Feature": selected_features
})

selected_df.to_csv(
    RESULTS_DIR / "selected_features_step15.csv",
    index=False
)



joblib.dump(
    best_pipeline,
    RESULTS_DIR / "best_feature_selection_candidate.pkl"
)

print("\n====================================")
print("STEP 15 COMPLETED SUCCESSFULLY")
print("====================================")

print("Best Experiment:", best_experiment)
print("Selected Features:", len(selected_features))
print("Original Samples Preserved:", len(df))

print("\nResults saved in results folder.")