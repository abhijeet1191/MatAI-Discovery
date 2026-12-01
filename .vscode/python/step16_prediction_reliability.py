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
    X,
    y,
    test_size=0.40,
    random_state=42
)

X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp,
    y_temp,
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


print("\nCalculating calibration residuals...")

cal_predictions = model.predict(X_cal)

cal_errors = np.abs(
    y_cal.to_numpy() - cal_predictions
)

n_cal = len(cal_errors)

q_level = np.ceil(
    (n_cal + 1) * (1 - ALPHA)
) / n_cal

if q_level > 1:
    raise ValueError("Calibration dataset too small.")

q_hat = np.quantile(
    cal_errors,
    q_level,
    method="higher"
)

print("\nCalibration Quantile:", q_hat)


print("\nGenerating test predictions...")

test_predictions = model.predict(X_test)

lower_bound = test_predictions - q_hat
upper_bound = test_predictions + q_hat

actual = y_test.to_numpy()

covered = (
    (actual >= lower_bound) &
    (actual <= upper_bound)
)

coverage = covered.mean()

interval_width = upper_bound - lower_bound

print("\n========== OVERALL RELIABILITY ==========")

print("Target Coverage:", (1 - ALPHA) * 100, "%")
print("Actual Test Coverage:", coverage * 100, "%")
print("Average Interval Width:", interval_width.mean())
print("Calibration Quantile:", q_hat)


mae = mean_absolute_error(
    actual,
    test_predictions
)

rmse = np.sqrt(
    mean_squared_error(actual, test_predictions)
)

r2 = r2_score(
    actual,
    test_predictions
)

print("\n========== TEST MODEL PERFORMANCE ==========")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


prediction_df = pd.DataFrame({

    "Composition": df.loc[X_test.index, "composition"].to_numpy(),

    "Actual Band Gap": actual,

    "Predicted Band Gap": test_predictions,

    "Lower Bound 90%": lower_bound,

    "Upper Bound 90%": upper_bound,

    "Absolute Error": np.abs(actual - test_predictions),

    "Interval Width": interval_width,

    "Covered": covered

})

prediction_df.to_csv(
    RESULTS_DIR / "prediction_reliability_results.csv",
    index=False
)


print("\n========== GROUP-WISE RELIABILITY ==========")

bins = [-0.001, 0, 1, 3, 5, 8, np.inf]

labels = [
    "Zero",
    "0-1 eV",
    "1-3 eV",
    "3-5 eV",
    "5-8 eV",
    "Above 8 eV"
]

prediction_df["Band Gap Group"] = pd.cut(
    prediction_df["Actual Band Gap"],
    bins=bins,
    labels=labels
)

group_results = []

for group_name, group in prediction_df.groupby(
    "Band Gap Group",
    observed=False
):

    if group.empty:
        continue

    group_results.append({

        "Band Gap Group": str(group_name),

        "Samples": len(group),

        "Coverage Percentage": (
            group["Covered"].mean() * 100
        ),

        "Average Interval Width": (
            group["Interval Width"].mean()
        ),

        "MAE": group["Absolute Error"].mean()

    })

group_results_df = pd.DataFrame(group_results)

print(group_results_df.to_string(index=False))

group_results_df.to_csv(
    RESULTS_DIR / "group_wise_prediction_reliability.csv",
    index=False
)


summary = pd.DataFrame([{

    "Target Coverage": 90,

    "Actual Test Coverage": coverage * 100,

    "Calibration Quantile": q_hat,

    "Average Interval Width": interval_width.mean(),

    "Test MAE": mae,

    "Test RMSE": rmse,

    "Test R2": r2,

    "Training Samples": len(X_train),

    "Calibration Samples": len(X_cal),

    "Test Samples": len(X_test)

}])

summary.to_csv(
    RESULTS_DIR / "prediction_reliability_summary.csv",
    index=False
)

print("\n====================================")
print("STEP 16 COMPLETED SUCCESSFULLY")
print("====================================")

print("All reliability results saved.")