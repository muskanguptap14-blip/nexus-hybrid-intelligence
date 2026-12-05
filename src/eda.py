"""to perform eda on the processed dataset"""
import pandas as pd
from pathlib import Path

# Find the project folder
project_root = Path(__file__).resolve().parent.parent

# Load the processed dataset
data_file = project_root / "data" / "processed" / "sms_spam.csv"
df = pd.read_csv(data_file)

# 1. Inspect the first few rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# 2. Check dataset size
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 3. Check column information
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 4. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 5. Check duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# 6. Check label distribution
print("\n--- LABEL DISTRIBUTION ---")
print(df["label"].value_counts())

# 7. class percentages
print("\n--- CLASS PERCENTAGES ---")
print(df["label"].value_counts(normalize=True) * 100)

# 8.  message length
df["message_length"] = df["message"].str.len()

print("\n--- MESSAGE LENGTH STATISTICS ---")
print(df["message_length"].describe())
