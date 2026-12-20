import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance


print("\n" + "=" * 60)
print("STEP 12 - FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"

MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print("\nChecking Required Files...")

for file_path in [DATA_PATH, MODEL_PATH]:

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
        f"Missing columns: {missing_columns}"
    )


print("\n========== DATA VALIDATION ==========")

df["gap expt"] = pd.to_numeric(
    df["gap expt"],
    errors="coerce"
)

initial_rows = len(df)

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
).copy()

print("Removed Invalid Rows:", initial_rows - len(df))

if df.empty:
    raise ValueError("No valid dataset rows available.")

X = df.drop(
    columns=[
        "gap expt",
        "composition",
        "reduced_formula"
    ]
)

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.dropna(
    axis=1,
    how="all"
)

y = df["gap expt"].astype(float)

groups = (
    df["reduced_formula"]
    .astype(str)
    .str.strip()
)

if groups.eq("").any():
    raise ValueError("Empty composition groups detected.")

print("Final Dataset Shape:", df.shape)
print("Feature Count:", X.shape[1])
print("Total Samples:", len(X))
print("Unique Compositions:", groups.nunique())


print("\nLoading Step 4 Champion Model...")

model = joblib.load(MODEL_PATH)

if not hasattr(model, "named_steps"):

    raise TypeError(
        "Expected a scikit-learn Pipeline model."
    )

if "model" not in model.named_steps:

    raise ValueError(
        "Pipeline does not contain a 'model' step."
    )

tree_model = model.named_steps["model"]

print("Model Loaded Successfully")
print("Estimator:", type(tree_model).__name__)


print("\n========== FEATURE COMPATIBILITY ==========")

expected_features = getattr(
    tree_model,
    "n_features_in_",
    None
)

print("Dataset Features:", X.shape[1])
print("Model Expected Features:", expected_features)

if expected_features is not None:

    if expected_features != X.shape[1]:

        raise ValueError(
            "Feature count mismatch between dataset and model."
        )

if hasattr(model, "feature_names_in_"):

    model_features = list(model.feature_names_in_)

    if model_features != list(X.columns):

        raise ValueError(
            "Feature names or order do not match the trained model."
        )

print("Feature Compatibility: PASSED")


print("\n========== GROUP-AWARE TEST SPLIT ==========")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]
test_groups = groups.iloc[test_idx]

overlap = set(train_groups).intersection(
    set(test_groups)
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

print("Training Unique Groups:", train_groups.nunique())
print("Testing Unique Groups:", test_groups.nunique())

print("Overlapping Groups:", len(overlap))

if overlap:
    raise RuntimeError(
        "Composition leakage detected!"
    )

print("Group Separation: PASSED")


print("\n========== GLOBAL TREE FEATURE IMPORTANCE ==========")

if not hasattr(tree_model, "feature_importances_"):

    raise TypeError(
        "Loaded estimator does not support feature_importances_."
    )

tree_importance = tree_model.feature_importances_

if len(tree_importance) != X.shape[1]:

    raise ValueError(
        "Feature importance count does not match dataset features."
    )

importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance": tree_importance

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "Rank",
    range(1, len(importance_df) + 1)
)

print("\nTop 20 Global Features:")

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    RESULTS_DIR / "global_feature_importance.csv",
    index=False
)


print("\n========== OVERALL PERMUTATION IMPORTANCE ==========")

print("Calculating permutation importance...")
print("Test Samples:", len(X_test))
print("Scoring: Negative MAE")
print("Repeats: 10")

permutation = permutation_importance(

    model,

    X_test,

    y_test,

    scoring="neg_mean_absolute_error",

    n_repeats=10,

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
).reset_index(drop=True)

permutation_df.insert(
    0,
    "Rank",
    range(1, len(permutation_df) + 1)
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

HIGH_GAP_THRESHOLD = 3.0

high_gap_mask = y_test >= HIGH_GAP_THRESHOLD

X_high = X_test.loc[high_gap_mask]

y_high = y_test.loc[high_gap_mask]

print("High Band Gap Threshold:", HIGH_GAP_THRESHOLD, "eV")
print("High Band Gap Test Samples:", len(X_high))

high_gap_status = "not_calculated"

if len(X_high) >= 10:

    print("\nCalculating High Band Gap Permutation Importance...")

    high_permutation = permutation_importance(

        model,

        X_high,

        y_high,

        scoring="neg_mean_absolute_error",

        n_repeats=10,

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
    ).reset_index(drop=True)

    high_df.insert(
        0,
        "Rank",
        range(1, len(high_df) + 1)
    )

    print("\nTop 20 High Band Gap Features:")

    print(
        high_df.head(20).to_string(index=False)
    )

    high_df.to_csv(
        RESULTS_DIR / "high_bandgap_feature_importance.csv",
        index=False
    )

    high_gap_status = "completed"

else:

    print(
        "Insufficient high band gap samples "
        "for reliable permutation analysis."
    )

    high_df = pd.DataFrame()


print("\n========== FEATURE IMPORTANCE SUMMARY ==========")

top_tree_feature = importance_df.iloc[0]["Feature"]

top_permutation_feature = permutation_df.iloc[0]["Feature"]

print("Top Tree Importance Feature:", top_tree_feature)

print("Top Permutation Importance Feature:", top_permutation_feature)

print(
    "Total Features Analysed:",
    len(importance_df)
)


audit = {

    "step": 12,

    "status": "completed",

    "model": type(tree_model).__name__,

    "total_samples": int(len(df)),

    "feature_count": int(X.shape[1]),

    "training_samples": int(len(X_train)),

    "testing_samples": int(len(X_test)),

    "overlapping_compositions": int(len(overlap)),

    "validation_strategy": "GroupShuffleSplit",

    "random_state": 42,

    "permutation_repeats": 10,

    "high_band_gap_threshold": HIGH_GAP_THRESHOLD,

    "high_band_gap_samples": int(len(X_high)),

    "high_band_gap_analysis": high_gap_status,

    "top_tree_feature": str(top_tree_feature),

    "top_permutation_feature": str(top_permutation_feature)

}

with open(
    RESULTS_DIR / "step12_feature_importance_audit.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        audit,
        file,
        indent=4
    )


print("\n========== STEP 12 OUTPUT VERIFICATION ==========")

output_files = [

    "global_feature_importance.csv",

    "permutation_feature_importance.csv",

    "step12_feature_importance_audit.json"

]

if high_gap_status == "completed":

    output_files.append(
        "high_bandgap_feature_importance.csv"
    )

for filename in output_files:

    file_path = RESULTS_DIR / filename

    if file_path.exists():

        print("[OK]", filename)

    else:

        raise FileNotFoundError(
            f"Output file missing: {filename}"
        )


print("\n" + "=" * 60)

print("STEP 12 - FINAL SUMMARY")

print("=" * 60)

print("Model:", type(tree_model).__name__)

print("Total Samples:", len(df))

print("Features:", X.shape[1])

print("Test Samples:", len(X_test))

print("Overlapping Compositions:", len(overlap))

print("Top Tree Feature:", top_tree_feature)

print("Top Permutation Feature:", top_permutation_feature)

print("High Band Gap Samples:", len(X_high))

print("\nSTEP 12 COMPLETED SUCCESSFULLY!")

print("=" * 60)