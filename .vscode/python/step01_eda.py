
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

file_path = Path("matbench_expt_gap.csv")
df = pd.read_csv(file_path)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nBand Gap Statistics:")
print(df["gap expt"].describe())

plt.figure(figsize=(8, 5))
sns.histplot(df["gap expt"].dropna(), bins=30, kde=True)

plt.title("Experimental Band Gap Distribution")
plt.xlabel("Band Gap (eV)")
plt.ylabel("Number of Materials")
plt.tight_layout()
plt.show()

