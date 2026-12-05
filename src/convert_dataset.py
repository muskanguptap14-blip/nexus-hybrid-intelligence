
import pandas as pd
from pathlib import Path

# Locate the NEXUS project folder
project_root = Path(__file__).resolve().parent.parent

# File locations
raw_file = project_root / "data" / "raw" / "SMSSpamCollection"
processed_folder = project_root / "data" / "processed"

# Create processed folder if it doesn't exist
processed_folder.mkdir(parents=True, exist_ok=True)

# Read the original dataset
df = pd.read_csv(
    raw_file,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Save the converted dataset
output_file = processed_folder / "sms_spam.csv"
df.to_csv(output_file, index=False)

print("Dataset converted successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nLabel distribution:")
print(df["label"].value_counts())
print("\nSaved to:", output_file)
