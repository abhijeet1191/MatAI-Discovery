import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"

IMPORTANCE_PATH = BASE_DIR / "results" / "global_feature_importance.csv"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


print("=" * 60)
print("STEP 13 - FEATURE CORRELATION AND STABILITY ANALYSIS")
print("=" * 60)

print("\nChecking Required Files...")

required_files = [
    DATA_PATH,
    MODEL_PATH,
    IMPORTANCE_PATH
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file missing: {file_path}"
        )

    print("[OK]", file_path.name)


print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

required_columns = [
    "gap expt",
    "composition",
    "reduced_formula"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

valid_mask = (
    df["gap expt"].notna()
    & df["reduced_formula"].notna()
    & df["composition"].notna()
)

removed_rows = len(df) - valid_mask.sum()

df = df.loc[valid_mask].reset_index(drop=True)

print("\n========== DATA VALIDATION ==========")

print("Removed Invalid Rows:", removed_rows)

print("Final Dataset Shape:", df.shape)

print("Total Samples:", len(df))

print(
    "Unique Compositions:",
    df["reduced_formula"].nunique()
)


X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

y = df["gap expt"]

groups = df["reduced_formula"].astype(str)


X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

all_empty = X.columns[X.isna().all()].tolist()

if all_empty:
    X = X.drop(columns=all_empty)

print("\n========== FEATURE VALIDATION ==========")

print("Feature Count:", X.shape[1])

print("Target Samples:", len(y))

print("Group Count:", groups.nunique())

if X.shape[1] == 0:
    raise ValueError("No valid numerical features available.")


print("\nLoading Step 4 Champion Model...")

saved_model = joblib.load(MODEL_PATH)

if not hasattr(saved_model, "named_steps"):
    raise TypeError(
        "Expected a sklearn Pipeline with named steps."
    )

if "imputer" not in saved_model.named_steps:
    raise ValueError("Model pipeline has no imputer step.")

if "model" not in saved_model.named_steps:
    raise ValueError("Model pipeline has no model step.")


estimator = saved_model.named_steps["model"]

print("Model Loaded Successfully")

print("Estimator:", type(estimator).__name__)


print("\n========== FEATURE COMPATIBILITY ==========")

expected_features = getattr(
    estimator,
    "n_features_in_",
    None
)

print("Dataset Features:", X.shape[1])

print("Model Expected Features:", expected_features)

if expected_features is not None:
    if X.shape[1] != expected_features:
        raise ValueError(
            "Feature count mismatch between dataset and model."
        )

model_feature_names = getattr(
    estimator,
    "feature_names_in_",
    None
)

if model_feature_names is not None:

    if list(model_feature_names) != list(X.columns):
        raise ValueError(
            "Feature names/order mismatch with trained model."
        )

print("Feature Compatibility: PASSED")

print("\n========== TOP FEATURE CORRELATION ==========")

importance_df = pd.read_csv(IMPORTANCE_PATH)

required_importance_columns = [
    "Feature",
    "Importance"
]

if not all(
    col in importance_df.columns
    for col in required_importance_columns
):
    raise ValueError(
        "Invalid global feature importance file."
    )

importance_df["Importance"] = pd.to_numeric(
    importance_df["Importance"],
    errors="coerce"
)

importance_df = importance_df.dropna(
    subset=["Importance"]
)

top_features = (
    importance_df.sort_values(
        "Importance",
        ascending=False
    )["Feature"]
    .drop_duplicates()
    .head(20)
    .tolist()
)

top_features = [
    feature for feature in top_features
    if feature in X.columns
]

if len(top_features) < 2:
    raise ValueError(
        "Not enough valid features for correlation analysis."
    )


correlation = X[top_features].corr(
    method="spearman"
)

correlation.to_csv(
    RESULTS_DIR / "top_feature_correlation.csv"
)


high_pairs = []

for i in range(len(top_features)):

    for j in range(i + 1, len(top_features)):

        feature1 = top_features[i]

        feature2 = top_features[j]

        value = correlation.loc[
            feature1,
            feature2
        ]

        if pd.notna(value) and abs(value) >= 0.90:

            high_pairs.append({
                "Feature 1": feature1,
                "Feature 2": feature2,
                "Spearman Correlation": value
            })


high_corr_df = pd.DataFrame(
    high_pairs,
    columns=[
        "Feature 1",
        "Feature 2",
        "Spearman Correlation"
    ]
)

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

N_SPLITS = 5

TOP_K = 20

N_REPEATS = 5

cv = GroupKFold(
    n_splits=N_SPLITS
)

stability_results = []

fold_results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups),
    start=1
):

    print("\n" + "-" * 45)

    print(f"Processing Fold {fold}/{N_SPLITS}")

    X_train = X.iloc[train_idx]

    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]

    y_val = y.iloc[val_idx]

    train_groups = set(groups.iloc[train_idx])

    val_groups = set(groups.iloc[val_idx])

    overlap = train_groups.intersection(val_groups)

    print("Training Samples:", len(X_train))

    print("Validation Samples:", len(X_val))

    print("Training Unique Groups:", len(train_groups))

    print("Validation Unique Groups:", len(val_groups))

    print("Overlapping Groups:", len(overlap))

    if overlap:
        raise ValueError(
            f"Group leakage detected in Fold {fold}!"
        )

    fold_model = clone(saved_model)

    fold_model.fit(
        X_train,
        y_train
    )

    predictions = fold_model.predict(X_val)

    baseline_mae = mean_absolute_error(
        y_val,
        predictions
    )

    permutation = permutation_importance(
        fold_model,
        X_val,
        y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=N_REPEATS,
        random_state=42 + fold,
        n_jobs=-1
    )


    fold_importance = pd.DataFrame({

        "Fold": fold,

        "Feature": X.columns,

        "Importance Mean": permutation.importances_mean,

        "Importance Std": permutation.importances_std

    })


    fold_importance["Rank"] = (
        fold_importance["Importance Mean"]
        .rank(
            ascending=False,
            method="min"
        )
    )

    stability_results.extend(
        fold_importance.to_dict("records")
    )


    top_fold_features = (
        fold_importance.sort_values(
            "Importance Mean",
            ascending=False
        )
        .head(TOP_K)
    )


    print("Baseline MAE:", round(baseline_mae, 6))

    print(
        "Top Feature:",
        fold_importance.sort_values(
            "Importance Mean",
            ascending=False
        ).iloc[0]["Feature"]
    )


    fold_results.append({

        "Fold": fold,

        "Training Samples": len(X_train),

        "Validation Samples": len(X_val),

        "Overlapping Groups": len(overlap),

        "Baseline MAE": baseline_mae,

        "Top Feature": top_fold_features.iloc[0]["Feature"]

    })


print("\n========== FEATURE STABILITY SUMMARY ==========")

stability_df = pd.DataFrame(
    stability_results
)

stability_df.to_csv(
    RESULTS_DIR / "feature_stability_by_fold.csv",
    index=False
)


stability_df["Selected Top 20"] = (
    stability_df["Rank"] <= TOP_K
)


summary = (
    stability_df.groupby("Feature")
    .agg(

        Mean_Importance=(
            "Importance Mean",
            "mean"
        ),

        Std_Importance=(
            "Importance Mean",
            "std"
        ),

        Mean_Importance_Std=(
            "Importance Std",
            "mean"
        ),

        Selection_Count=(
            "Selected Top 20",
            "sum"
        )

    )
    .reset_index()
)


summary["Selection_Percentage"] = (
    summary["Selection_Count"] / N_SPLITS * 100
)


summary = summary.sort_values(
    by=[
        "Selection_Count",
        "Mean_Importance"
    ],
    ascending=[
        False,
        False
    ]
)


print("\nTop 25 Stable Features:")

print(
    summary.head(25).to_string(index=False)
)


summary.to_csv(
    RESULTS_DIR / "feature_stability_summary.csv",
    index=False
)

fold_results_df = pd.DataFrame(
    fold_results
)

fold_results_df.to_csv(
    RESULTS_DIR / "step13_fold_results.csv",
    index=False
)

print("\n========== FINAL SUMMARY ==========")

print("Total Features Analysed:", X.shape[1])

print("Number of Folds:", N_SPLITS)

print("Top 20 Selection Method: GroupKFold")

print(
    "Group Leakage:",
    int(fold_results_df["Overlapping Groups"].sum())
)

print(
    "Mean Fold MAE:",
    round(
        fold_results_df["Baseline MAE"].mean(),
        6
    )
)

print(
    "Most Stable Feature:",
    summary.iloc[0]["Feature"]
)

audit = {

    "step": 13,

    "analysis": "Feature Correlation and Stability",

    "samples": int(len(df)),

    "features": int(X.shape[1]),

    "unique_groups": int(groups.nunique()),

    "validation_strategy": "GroupKFold",

    "folds": N_SPLITS,

    "top_correlation_features": len(top_features),

    "high_correlation_pairs": len(high_corr_df),

    "group_leakage": int(
        fold_results_df["Overlapping Groups"].sum()
    ),

    "mean_fold_mae": float(
        fold_results_df["Baseline MAE"].mean()
    ),

    "top_stable_feature": str(
        summary.iloc[0]["Feature"]
    ),

    "status": "SUCCESS"

}


with open(
    RESULTS_DIR / "step13_feature_stability_audit.json",
    "w"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )

print("\n========== STEP 13 OUTPUT VERIFICATION ==========")

output_files = [

    "top_feature_correlation.csv",

    "highly_correlated_features.csv",

    "feature_stability_by_fold.csv",

    "feature_stability_summary.csv",

    "step13_fold_results.csv",

    "step13_feature_stability_audit.json"

]


for filename in output_files:

    path = RESULTS_DIR / filename

    if path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Output file missing: {filename}"
        )


print("\n" + "=" * 55)

print("STEP 13 COMPLETED SUCCESSFULLY!")

print("=" * 55)