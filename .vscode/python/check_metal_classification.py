from matminer.datasets import load_dataset

print("Loading MatBench Metal Classification Dataset...")

df = load_dataset("matbench_expt_is_metal")

print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nMetal Distribution:")
print(df["is_metal"].value_counts())

print("\nMetal Percentage:")
print(df["is_metal"].value_counts(normalize=True) * 100)

print("\nChecking CsGdO3...")

mask = df["composition"].astype(str).str.contains(
    "CsGdO3",
    case=False,
    regex=False
)

print(df.loc[mask].to_string(index=False))

if mask.sum() == 0:
    print("CsGdO3 not found in metal classification dataset.")