import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

OLD_MODEL_PATH = RESULTS_DIR / "best_extra_trees_model.pkl"
NEW_MODEL_PATH = RESULTS_DIR / "best_bandgap_model_candidate.pkl"

print("Loading dataset and models...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

old_model = joblib.load(OLD_MODEL_PATH)
new_model = joblib.load(NEW_MODEL_PATH)

models = {
    "Original Extra Trees": old_model,
    "Optimized Candidate": new_model
}

results = []
predictions = {}

print("\n========== OVERALL MODEL COMPARISON ==========")

for name, model in models.items():

    pred = model.predict(X_test)
    predictions[name] = pred

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    RESULTS_DIR / "step12_fair_model_comparison.csv",
    index=False
)

print("\n========== BAND GAP GROUP COMPARISON ==========")

bins = [-0.001, 0, 1, 3, 5, 8, np.inf]

labels = [
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

group_df = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Original Prediction": predictions["Original Extra Trees"],
    "Optimized Prediction": predictions["Optimized Candidate"]
})

group_df["Band Gap Group"] = pd.cut(
    group_df["Actual"],
    bins=bins,
    labels=labels
)

group_results = []

for group, data in group_df.groupby(
    "Band Gap Group", observed=False
):

    if data.empty:
        continue

    for model_name, column in [
        ("Original Extra Trees", "Original Prediction"),
        ("Optimized Candidate", "Optimized Prediction")
    ]:

        mae = mean_absolute_error(
            data["Actual"], data[column]
        )

        rmse = np.sqrt(mean_squared_error(
            data["Actual"], data[column]
        ))

        group_results.append({
            "Band Gap Group": group,
            "Model": model_name,
            "Samples": len(data),
            "MAE": mae,
            "RMSE": rmse
        })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "step12_group_comparison.csv",
    index=False
)

print("\nStep 12 completed successfully!")
print("Comparison files saved in results folder.")