import pandas as pd

df = pd.read_csv("week2_preprocessing/clean_manifest.csv")

print("Columns:")
print(df.columns.tolist())

print("\nDataset split counts:")
print(df["split"].value_counts())

print("\nSample records:")
print(df.head(3).to_string())