import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
MODEL_PATH = BASE_DIR / "results" / "best_extra_trees_model.pkl"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.10

BINS = [-np.inf, 0, 1, 3, 5, 8, np.inf]

LABELS = [
    " 0 eV or below",
    " 0-1 eV",
    " 1-3 eV",
    " 3-5 eV",
    " 5-8 eV",
    " Above 8 eV"
]


print("\nLoading dataset and model...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

saved_model = joblib.load(MODEL_PATH)

print("Total Samples:", len(df))
print("Input Features:", X.shape[1])


X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42
)

X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42
)

print("\n========== DATA DISTRIBUTION ==========")

print("Training Samples:", len(X_train))
print("Calibration Samples:", len(X_cal))
print("Test Samples:", len(X_test))


print("\nTraining Extra Trees model...")

model = clone(saved_model)

model.fit(X_train, y_train)


print("\nGenerating calibration predictions...")

cal_pred = model.predict(X_cal)

cal_errors = np.abs(
    y_cal.to_numpy() - cal_pred
)

cal_groups = pd.cut(
    cal_pred,
    bins=BINS,
    labels=LABELS
)


def conformal_quantile(errors, alpha=0.10):

    errors = np.asarray(errors)

    n = len(errors)

    if n == 0:
        return np.nan

    rank = int(np.ceil((n + 1) * (1 - alpha)))

    if rank > n:
        return np.inf

    return np.sort(errors)[rank - 1]


global_q = conformal_quantile(
    cal_errors,
    ALPHA
)

print("\nGlobal Calibration Quantile:", global_q)


print("\n========== GROUP-WISE CALIBRATION ==========")

group_quantiles = {}

calibration_results = []

for group in LABELS:

    mask = np.asarray(cal_groups == group)

    errors = cal_errors[mask]

    n = len(errors)

    if n < 20:

        q = global_q
        method = "Global fallback"

    else:

        q = conformal_quantile(errors, ALPHA)

        if not np.isfinite(q):
            q = global_q
            method = "Global fallback"
        else:
            method = "Group calibration"

    group_quantiles[group] = q

    calibration_results.append({

        "Predicted Band Gap Group": group,

        "Calibration Samples": n,

        "Calibration Quantile": q,

        "Method": method

    })

    print(
        group,
        "| Samples:", n,
        "| Quantile:", q,
        "| Method:", method
    )


print("\nGenerating test predictions...")

test_pred = model.predict(X_test)

test_groups = pd.cut(
    test_pred,
    bins=BINS,
    labels=LABELS
)

test_quantiles = np.array([
    group_quantiles[str(group)]
    for group in test_groups
])

lower = test_pred - test_quantiles

upper = test_pred + test_quantiles

actual = y_test.to_numpy()

covered = (
    (actual >= lower) &
    (actual <= upper)
)

interval_width = upper - lower


print("\n========== OVERALL RELIABILITY ==========")

print("Target Coverage:", 90, "%")

print(
    "Actual Test Coverage:",
    covered.mean() * 100,
    "%"
)

print(
    "Average Interval Width:",
    interval_width.mean()
)


print("\n========== PREDICTED GROUP RELIABILITY ==========")

prediction_df = pd.DataFrame({

    "Composition": df.loc[X_test.index, "composition"].to_numpy(),

    "Actual Band Gap": actual,

    "Predicted Band Gap": test_pred,

    "Predicted Group": [str(g) for g in test_groups],

    "Lower Bound": lower,

    "Upper Bound": upper,

    "Interval Width": interval_width,

    "Covered": covered

})

results = []

for group, data in prediction_df.groupby(
    "Predicted Group"
):

    results.append({

        "Predicted Group": group,

        "Samples": len(data),

        "Coverage Percentage": data["Covered"].mean() * 100,

        "Average Interval Width": data["Interval Width"].mean(),

        "MAE": mean_absolute_error(
            data["Actual Band Gap"],
            data["Predicted Band Gap"]
        )

    })

group_results = pd.DataFrame(results)

print(group_results.to_string(index=False))


prediction_df.to_csv(
    RESULTS_DIR / "step17_groupwise_predictions.csv",
    index=False
)

group_results.to_csv(
    RESULTS_DIR / "step17_groupwise_reliability.csv",
    index=False
)

pd.DataFrame(calibration_results).to_csv(
    RESULTS_DIR / "step17_calibration_quantiles.csv",
    index=False
)


mae = mean_absolute_error(actual, test_pred)

rmse = np.sqrt(
    mean_squared_error(actual, test_pred)
)

r2 = r2_score(actual, test_pred)

summary = pd.DataFrame([{

    "Target Coverage": 90,

    "Actual Coverage": covered.mean() * 100,

    "Average Interval Width": interval_width.mean(),

    "MAE": mae,

    "RMSE": rmse,

    "R2": r2

}])

summary.to_csv(
    RESULTS_DIR / "step17_summary.csv",
    index=False
)

print("\n====================================")
print("STEP 17 COMPLETED SUCCESSFULLY")
print("====================================")

print("All results saved in results folder.")