import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"
IMPORTANCE_PATH = BASE_DIR / "results" / "global_feature_importance.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

print("Loading dataset, model and feature importance...")

df = pd.read_csv(DATA_PATH)
importance_df = pd.read_csv(IMPORTANCE_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")


print("\n========== TOP FEATURE CORRELATION ==========")

top_features = (
    importance_df.sort_values(
        "Importance",
        ascending=False
    )["Feature"]
    .head(20)
    .tolist()
)

top_features = [
    feature for feature in top_features
    if feature in X.columns
]

correlation = X[top_features].corr(method="spearman")

correlation.to_csv(
    RESULTS_DIR / "top_feature_correlation.csv"
)

high_pairs = []

for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):

        feature1 = top_features[i]
        feature2 = top_features[j]

        value = correlation.loc[feature1, feature2]

        if abs(value) >= 0.90:

            high_pairs.append({
                "Feature 1": feature1,
                "Feature 2": feature2,
                "Spearman Correlation": value
            })

high_corr_df = pd.DataFrame(high_pairs)

print("Top Features Analysed:", len(top_features))
print("Highly Correlated Pairs:", len(high_corr_df))

if not high_corr_df.empty:
    print(high_corr_df.to_string(index=False))
else:
    print("No feature pairs with correlation >= 0.90.")

high_corr_df.to_csv(
    RESULTS_DIR / "highly_correlated_features.csv",
    index=False
)


print("\n========== FEATURE STABILITY ANALYSIS ==========")

saved_model = joblib.load(MODEL_PATH)

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

stability_results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y), start=1
):

    print(f"\nEvaluating Fold {fold}/5...")

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    fold_model = clone(saved_model)

    fold_model.fit(X_train, y_train)

    baseline_pred = fold_model.predict(X_val)

    baseline_mae = mean_absolute_error(
        y_val,
        baseline_pred
    )

    permutation = permutation_importance(
        fold_model,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=42,
        n_jobs=-1
    )

    fold_importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": permutation.importances_mean
    })

    fold_importance = fold_importance.sort_values(
        "Importance",
        ascending=False
    )

    top_fold_features = fold_importance.head(20)

    for _, row in top_fold_features.iterrows():

        stability_results.append({
            "Fold": fold,
            "Feature": row["Feature"],
            "Importance": row["Importance"]
        })

    print("Baseline MAE:", round(baseline_mae, 5))
    print("Top Feature:", fold_importance.iloc[0]["Feature"])


print("\n========== FEATURE STABILITY SUMMARY ==========")

stability_df = pd.DataFrame(stability_results)

summary = (
    stability_df.groupby("Feature")
    .agg(
        Mean_Importance=("Importance", "mean"),
        Std_Importance=("Importance", "std"),
        Selection_Count=("Fold", "nunique")
    )
    .reset_index()
)

summary["Selection_Percentage"] = (
    summary["Selection_Count"] / 5 * 100
)

summary = summary.sort_values(
    by=["Selection_Count", "Mean_Importance"],
    ascending=[False, False]
)

print(
    summary.head(25).to_string(index=False)
)

summary.to_csv(
    RESULTS_DIR / "feature_stability_summary.csv",
    index=False
)

stability_df.to_csv(
    RESULTS_DIR / "feature_stability_by_fold.csv",
    index=False
)

print("\nFEATURE STABILITY ANALYSIS COMPLETED!")

print("Results saved:")
print("1. top_feature_correlation.csv")
print("2. highly_correlated_features.csv")
print("3. feature_stability_summary.csv")
print("4. feature_stability_by_fold.csv")