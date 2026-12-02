from matminer.datasets import load_dataset

print("Loading original MatBench dataset...")

df = load_dataset("matbench_expt_gap")

print("Original Dataset Shape:", df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nChecking CsGdO3...")

mask = df["composition"].astype(str).str.contains(
    "CsGdO3",
    case=False,
    regex=False
)

print(df.loc[mask].to_string(index=False))

if mask.sum() == 0:
    print("CsGdO3 not found in original dataset.")