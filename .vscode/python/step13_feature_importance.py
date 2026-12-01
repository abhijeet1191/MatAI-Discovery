import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("Loading dataset and trained model...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

model = joblib.load(MODEL_PATH)


print("\n========== GLOBAL FEATURE IMPORTANCE ==========")

tree_model = model.named_steps["model"]

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": tree_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 20 Important Features:")

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    RESULTS_DIR / "global_feature_importance.csv",
    index=False
)


print("\n========== OVERALL PERMUTATION IMPORTANCE ==========")

permutation = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance Mean": permutation.importances_mean,
    "Importance Std": permutation.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Importance Mean",
    ascending=False
)

print("\nTop 20 Permutation Features:")

print(
    permutation_df.head(20).to_string(index=False)
)

permutation_df.to_csv(
    RESULTS_DIR / "permutation_feature_importance.csv",
    index=False
)


print("\n========== HIGH BAND GAP FEATURE IMPORTANCE ==========")

high_gap_mask = y_test >= 3

X_high = X_test.loc[high_gap_mask]
y_high = y_test.loc[high_gap_mask]

print("High Band Gap Test Samples:", len(X_high))

if len(X_high) >= 10:

    high_permutation = permutation_importance(
        model,
        X_high,
        y_high,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    high_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance Mean": high_permutation.importances_mean,
        "Importance Std": high_permutation.importances_std
    })

    high_df = high_df.sort_values(
        by="Importance Mean",
        ascending=False
    )

    print("\nTop 20 High Band Gap Features:")

    print(
        high_df.head(20).to_string(index=False)
    )

    high_df.to_csv(
        RESULTS_DIR / "high_bandgap_feature_importance.csv",
        index=False
    )

else:
    print(
        "Not enough high band gap test samples "
        "for reliable permutation analysis."
    )

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("Results saved in results folder.")