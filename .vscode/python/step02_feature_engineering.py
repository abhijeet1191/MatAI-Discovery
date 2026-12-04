import pandas as pd
from pathlib import Path

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty


def main():

    print("Loading dataset...")

    df = pd.read_csv("matbench_expt_gap.csv")

    print("Original Dataset Shape:", df.shape)

    print("\nConverting chemical compositions...")

    compositions = [
        Composition(formula)
        for formula in df["composition"]
    ]

    featurizer = ElementProperty.from_preset("magpie")

    featurizer.set_n_jobs(1)

    print("\nGenerating numerical features...")

    features = featurizer.featurize_many(
        compositions,
        ignore_errors=True,
        pbar=True
    )

    X = pd.DataFrame(
        features,
        columns=featurizer.feature_labels()
    )

    y = df["gap expt"].reset_index(drop=True)

    valid_rows = X.notna().all(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    print("\nFeature Matrix Shape:", X.shape)
    print("Target Shape:", y.shape)

    print("\nFirst Five Rows:")
    print(X.head())


    print("\nSaving processed dataset...")

    valid_compositions = df.loc[
        valid_rows, "composition"
    ].reset_index(drop=True)

    reduced_formulas = valid_compositions.apply(
        lambda formula: Composition(formula).reduced_formula
    )

    processed = X.copy()

    processed.insert(
        0,
        "composition",
        valid_compositions
    )

    processed.insert(
        1,
        "reduced_formula",
        reduced_formulas
    )

    processed["gap expt"] = y

    Path("data").mkdir(exist_ok=True)

    processed.to_csv(
        "data/matai_features.csv",
        index=False
    )

    print("\nFeature Engineering Completed!")

    print("Final Dataset Shape:", processed.shape)

    print("Composition Column:", "Available")

    print("Reduced Formula Column:", "Available")

    print("Dataset saved successfully!")

    print("\nFeature Engineering Completed!")
    print("Dataset saved successfully!")


if __name__ == "__main__":
    main()
