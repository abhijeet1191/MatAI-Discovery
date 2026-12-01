
from matminer.datasets import load_dataset

print("Loading materials science dataset...")

df = load_dataset("matbench_expt_gap")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

df.to_csv("matbench_expt_gap.csv", index=False)

print("\nDataset saved successfully!")
