import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os

from sklearn.model_selection import train_test_split


print("Loading Dataset...")

df = pd.read_csv("data/matai_features.csv")

X = df.drop(
    columns=["gap expt", "composition", "reduced_formula"],
    errors="ignore"
)

y = df["gap expt"]

X = X.replace([np.inf, -np.inf], np.nan)

print("Dataset Shape:", X.shape)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\nLoading Optimized Extra Trees Model...")

model = joblib.load(
    "results/best_extra_trees_model.pkl"
)

imputer = model.named_steps["imputer"]
estimator = model.named_steps["model"]

print("\nChecking Feature Compatibility...")

print("Training Features:", X_train.shape[1])
print("Testing Features:", X_test.shape[1])
print("Model Expected Features:", estimator.n_features_in_)

assert X_train.shape[1] == estimator.n_features_in_, (
    "Feature mismatch between training data and saved model!"
)

print("Feature Compatibility: PASSED")

X_train_imp = imputer.transform(X_train)
X_test_imp = imputer.transform(X_test)


print("\nCreating SHAP Explainer...")

explainer = shap.TreeExplainer(estimator)

X_sample = X_test_imp[:200]

shap_values = explainer.shap_values(X_sample)


os.makedirs("results/shap", exist_ok=True)


print("\nGenerating Feature Importance...")

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=X.columns.tolist(),
    plot_type="bar",
    show=False
)

plt.title("SHAP Global Feature Importance")

plt.tight_layout()

plt.savefig(
    "results/shap/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nGenerating SHAP Summary Plot...")

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=X.columns.tolist(),
    show=False
)

plt.title("SHAP Summary Plot")

plt.tight_layout()

plt.savefig(
    "results/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "SHAP Importance": importance
})

importance_df = importance_df.sort_values(
    by="SHAP Importance",
    ascending=False
)

print("\nTop 20 Important Features:")

print(importance_df.head(20).to_string(index=False))

importance_df.to_csv(
    "results/shap/shap_feature_ranking.csv",
    index=False
)


print("\nSHAP Analysis Completed!")

print("Results saved in results/shap/")