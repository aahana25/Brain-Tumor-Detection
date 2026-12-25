import pandas as pd

df = pd.read_csv("week2_preprocessing/final_split_manifest.csv")

cls = df[df["task"] == "classification"]

print("Classification images by split and tumor class:")
print(pd.crosstab(cls["new_split"], cls["tumor_label"]))

print("\nTotal images:")
print(cls["new_split"].value_counts())

print("\nOriginal test set unchanged:")
print((cls[cls["new_split"] == "test"]["split"] == "test").all())