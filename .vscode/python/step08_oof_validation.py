import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "matai_features.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"]
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nGenerating out-of-fold predictions...")

oof_predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    n_jobs=1
)

mae = mean_absolute_error(y, oof_predictions)
rmse = np.sqrt(mean_squared_error(y, oof_predictions))
r2 = r2_score(y, oof_predictions)

print("\n========== OVERALL OOF RESULTS ==========")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

oof_df = pd.DataFrame({
    "Composition": df["composition"],
    "Reduced Formula": df["reduced_formula"],
    "Actual Band Gap": y,
    "OOF Predicted Band Gap": oof_predictions
})

oof_path = RESULTS_DIR / "oof_predictions.csv"
oof_df.to_csv(oof_path, index=False)

print("\n========== TiO2 OOF VALIDATION ==========")

tio2_rows = oof_df[
    oof_df["Reduced Formula"].astype(str).str.strip() == "TiO2"
]

if not tio2_rows.empty:

    print(tio2_rows.to_string(index=False))

    actual = tio2_rows["Actual Band Gap"].iloc[0]
    predicted = tio2_rows["OOF Predicted Band Gap"].iloc[0]

    print("\nActual TiO2 Band Gap:", actual)
    print("OOF Predicted TiO2 Band Gap:", predicted)
    print("Absolute Error:", abs(actual - predicted))

else:
    print("TiO2 record not found.")

tio2_path = RESULTS_DIR / "tio2_oof_validation.csv"
tio2_rows.to_csv(tio2_path, index=False)

print("\nOOF validation completed successfully!")
print("Saved:", oof_path)
print("Saved:", tio2_path)