import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

import os
import joblib


print("\nLoading Dataset...")

df = pd.read_csv("data/matai_features.csv")

print("Dataset Shape:", df.shape)


print("\n========== DATA LEAKAGE AUDIT ==========")

print("\nAvailable Composition Columns:")

composition_columns = [
    col for col in df.columns
    if any(key in col.lower()
           for key in ["composition", "formula", "material", "reduced"])
]

print(composition_columns)

print("\nDataset Columns:")
print(df.columns.tolist())


composition_groups = df["reduced_formula"].astype(str)

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

y = df["gap expt"]

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)


X = X.replace([np.inf, -np.inf], np.nan)


X = X.dropna(axis=1, how="all")

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

train_groups = composition_groups.loc[X_train.index]
test_groups = composition_groups.loc[X_test.index]

overlap = set(train_groups) & set(test_groups)

print("\n========== COMPOSITION LEAKAGE AUDIT ==========")

print("Unique Training Compositions:", train_groups.nunique())

print("Unique Testing Compositions:", test_groups.nunique())

print("Overlapping Compositions:", len(overlap))

print(
    "Overlap Percentage:",
    round(
        len(overlap) / max(test_groups.nunique(), 1) * 100,
        2
    ),
    "%"
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    )
}


baseline = DummyRegressor(strategy="mean")



baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

print("\nBaseline R2:",
      r2_score(y_test, baseline_pred))



results = []
predictions = {}

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    predictions[name] = y_pred

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)



results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


print("\n========== 5-FOLD CROSS VALIDATION ==========")

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_results = []

for name, model in models.items():

    print(f"\nCross Validating: {name}")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    scores = cross_validate(
    pipeline,
    X_train,
    y_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=-1,
        return_train_score=False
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

    print("MAE Mean:", np.mean(mae_scores))
    print("RMSE Mean:", np.mean(rmse_scores))
    print("R2 Mean:", np.mean(r2_scores))


cv_results_df = pd.DataFrame(cv_results)

print("\n========== CROSS VALIDATION RESULTS ==========")

print(cv_results_df.to_string(index=False))


cv_results_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

print("\n5-Fold Cross Validation Completed Successfully!")

print("Results saved: results/cross_validation_results.csv")


print("\n========== NON-ZERO BAND GAP CROSS VALIDATION ==========")

nonzero_train_mask = y_train > 0

X_nonzero = X_train.loc[
    nonzero_train_mask
].reset_index(drop=True)

y_nonzero = y_train.loc[
    nonzero_train_mask
].reset_index(drop=True)

print("\nNon-Zero Dataset Shape:", X_nonzero.shape)

print("Non-Zero Target Shape:", y_nonzero.shape)


cv_nonzero = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


nonzero_results = []


for name, model in models.items():

    print("\nEvaluating:", name)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X_nonzero,
        y_nonzero,
        cv=cv_nonzero,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=1
    )

    mae_mean = -scores["test_MAE"].mean()

    rmse_mean = -scores["test_RMSE"].mean()

    r2_mean = scores["test_R2"].mean()

    nonzero_results.append({

        "Model": name,

        "MAE": mae_mean,

        "RMSE": rmse_mean,

        "R2 Score": r2_mean

    })

    print("MAE:", mae_mean)

    print("RMSE:", rmse_mean)

    print("R2 Score:", r2_mean)


nonzero_results_df = pd.DataFrame(nonzero_results)

print("\n========== NON-ZERO CV RESULTS ==========")

print(nonzero_results_df.to_string(index=False))


nonzero_results_df.to_csv(
    "results/nonzero_cross_validation_results.csv",
    index=False
)

print("\nNon-Zero Cross Validation Completed!")

print("Results saved successfully!")

plt.figure(figsize=(9, 6))

for name, pred in predictions.items():

    plt.scatter(
        y_test,
        pred,
        alpha=0.4,
        label=name
    )

min_value = min(y_test.min(), min(p.min() for p in predictions.values()))
max_value = max(y_test.max(), max(p.max() for p in predictions.values()))

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Band Gap (eV)")
plt.ylabel("Predicted Band Gap (eV)")

plt.title("MatAI Discovery - Model Comparison")

plt.legend()
plt.tight_layout()

plt.savefig("results/model_comparison.png", dpi=300)

plt.show()



prediction_df = pd.DataFrame({
    "Actual": y_test.to_numpy()
})

for name, pred in predictions.items():
    prediction_df[name] = pred

prediction_df.to_csv(
    "results/predictions.csv",
    index=False
)


print("\nGenerating Advanced Analytics...")

os.makedirs("results", exist_ok=True)

best_model_name = cv_results_df.sort_values(
    by="CV R2 Mean",
    ascending=False
).iloc[0]["Model"]

best_predictions = predictions[best_model_name]


best_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", models[best_model_name])
])

best_pipeline.fit(X_train, y_train)

os.makedirs("results", exist_ok=True)

joblib.dump(
    best_pipeline,
    "results/best_extra_trees_model.pkl"
)

print("\nBest model saved successfully!")
print("Saved Model:", best_model_name)

print("\n========== SCIENTIFIC VALIDATION ==========")

zero_mask = y_test == 0
nonzero_mask = y_test > 0

print("\nTEST DATA DISTRIBUTION")

print("Total Test Samples:", len(y_test))
print("Zero Band Gap Samples:", zero_mask.sum())
print("Non-Zero Band Gap Samples:", nonzero_mask.sum())

best_predictions_array = np.asarray(best_predictions)

scientific_results = []


if zero_mask.sum() > 0:

    actual_zero = y_test.to_numpy()[zero_mask]

    predicted_zero = best_predictions_array[zero_mask]

    zero_mae = mean_absolute_error(
        actual_zero,
        predicted_zero
    )

    zero_rmse = np.sqrt(
        mean_squared_error(
            actual_zero,
            predicted_zero
        )
    )

    scientific_results.append({
        "Material Group": "Zero Band Gap",
        "Samples": len(actual_zero),
        "MAE": zero_mae,
        "RMSE": zero_rmse,
        "R2 Score": np.nan
    })


if nonzero_mask.sum() > 0:

    actual_nonzero = y_test.to_numpy()[nonzero_mask]

    predicted_nonzero = best_predictions_array[nonzero_mask]

    nonzero_mae = mean_absolute_error(
        actual_nonzero,
        predicted_nonzero
    )

    nonzero_rmse = np.sqrt(
        mean_squared_error(
            actual_nonzero,
            predicted_nonzero
        )
    )

    nonzero_r2 = r2_score(
        actual_nonzero,
        predicted_nonzero
    ) if len(actual_nonzero) > 1 else np.nan

    scientific_results.append({
        "Material Group": "Non-Zero Band Gap",
        "Samples": len(actual_nonzero),
        "MAE": nonzero_mae,
        "RMSE": nonzero_rmse,
        "R2 Score": nonzero_r2
    })


scientific_df = pd.DataFrame(scientific_results)

print("\nGROUP-WISE MODEL PERFORMANCE")

print(
    scientific_df.to_string(index=False)
)

scientific_df.to_csv(
    "results/scientific_validation_results.csv",
    index=False
)

print("\nScientific validation results saved.")

actual_predicted = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": best_predictions
})

actual_predicted.to_csv(
    "results/actual_vs_predicted.csv",
    index=False
)


residuals = y_test.to_numpy() - best_predictions

residual_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": best_predictions,
    "Residual": residuals
})

residual_df.to_csv(
    "results/residual_analysis.csv",
    index=False
)


plt.figure(figsize=(9, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Band Gap (eV)")
plt.ylabel("Residual Error")

plt.title(
    f"Residual Analysis - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    "results/residual_analysis.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(9, 6))

plt.hist(
    residuals,
    bins=30,
    edgecolor="black"
)

plt.xlabel("Prediction Error (eV)")
plt.ylabel("Frequency")

plt.title("Prediction Error Distribution")

plt.tight_layout()

plt.savefig(
    "results/prediction_error.png",
    dpi=300
)

plt.close()


evaluation_metrics = pd.DataFrame([{
    "Best Model": best_model_name,
    "MAE": mean_absolute_error(y_test, best_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, best_predictions)),
    "R2 Score": r2_score(y_test, best_predictions)
}])

evaluation_metrics.to_csv(
    "results/evaluation_metrics.csv",
    index=False
)


print("\nAdvanced Analytics Completed!")

print("Best Model:", best_model_name)
print(evaluation_metrics.to_string(index=False))

print("\nModel Training Completed Successfully!")

print("Results saved in results folder.")
