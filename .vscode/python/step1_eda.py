
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
file_path = Path("matbench_expt_gap.csv")
df = pd.read_csv(file_path)

# 1. Dataset shape
print("\nDataset Shape:")
print(df.shape)

# 2. First five rows
print("\nFirst Five Rows:")
print(df.head())

# 3. Column names
print("\nColumn Names:")
print(df.columns.tolist())

# 4. Dataset information
print("\nDataset Information:")
df.info()

# 5. Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# 7. Statistical summary of band gap
print("\nBand Gap Statistics:")
print(df["gap expt"].describe())

# 8. Band gap distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["gap expt"].dropna(), bins=30, kde=True)

plt.title("Experimental Band Gap Distribution")
plt.xlabel("Band Gap (eV)")
plt.ylabel("Number of Materials")
plt.tight_layout()
plt.show()

