import pandas as pd
import numpy as np
import joblib

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty


print("\nMATAl DISCOVERY - MATERIAL PREDICTION")

model_path = "results/best_extra_trees_model.pkl"

model = joblib.load(model_path)

print("\nOptimized Extra Trees Model Loaded!")


featurizer = ElementProperty.from_preset("magpie")
featurizer.set_n_jobs(1)

training_data = pd.read_csv("data/matai_features.csv")

feature_columns = training_data.drop(
    columns=["gap expt"]
).columns.tolist()


def predict_material(formula):

    try:

        composition = Composition(formula)

        features = featurizer.featurize(composition)

        input_data = pd.DataFrame(
            [features],
            columns=featurizer.feature_labels()
        )

        input_data = input_data.reindex(
            columns=feature_columns
        )

        input_data = input_data.replace(
            [np.inf, -np.inf],
            np.nan
        )

        prediction = model.predict(input_data)[0]

        return prediction

    except Exception as error:

        print("\nPrediction Error:", error)

        return None


print("\nAvailable Example Materials:")
print("1. Al2O3")
print("2. SiO2")
print("3. TiO2")
print("4. CsGdO3")

formula = input(
    "\nEnter Chemical Composition: "
).strip()


result = predict_material(formula)

if result is not None:

    print("\n" + "=" * 45)

    print("MATAl DISCOVERY PREDICTION RESULT")

    print("=" * 45)

    print("Material:", formula)

    print("Predicted Band Gap:",
          round(result, 4), "eV")

    print("=" * 45)

    print("\nPrediction Completed Successfully!")

else:

    print("\nUnable to predict this composition.")