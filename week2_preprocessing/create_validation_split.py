
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE / "clean_manifest.csv")

df["new_split"] = df["split"]

# Classification: 80% training, 20% validation
cls = df[
    (df["task"] == "classification") &
    (df["split"] == "train")
]

train_cls, val_cls = train_test_split(
    cls,
    test_size=0.20,
    random_state=42,
    stratify=cls["tumor_label"]
)

df.loc[val_cls.index, "new_split"] = "validation"

# Segmentation: split MRI images first
seg_images = df[
    (df["task"] == "segmentation") &
    (df["is_mask"] == False) &
    (df["split"] == "train")
].copy()

seg_train, seg_val = train_test_split(
    seg_images,
    test_size=0.20,
    random_state=42
)

# Use filename as the matching key
validation_names = set(seg_val["filename"])
training_names = set(seg_train["filename"])

# Assign MRI images and their masks to the same split
for idx, row in df[df["task"] == "segmentation"].iterrows():

    if row["is_mask"] == False:
        if row["filename"] in validation_names:
            df.loc[idx, "new_split"] = "validation"
        elif row["filename"] in training_names:
            df.loc[idx, "new_split"] = "train"

    else:
        linked_filename = Path(str(row["linked_image"])).name

        if linked_filename in validation_names:
            df.loc[idx, "new_split"] = "validation"
        elif linked_filename in training_names:
            df.loc[idx, "new_split"] = "train"

# Save final manifest
output = BASE / "final_split_manifest.csv"
df.to_csv(output, index=False)

print("========== SPLIT COMPLETED ==========")

print("\nClassification:")
print(df[df["task"] == "classification"]["new_split"].value_counts())

print("\nSegmentation:")
print(
    df[df["task"] == "segmentation"]
    .groupby(["new_split", "is_mask"])
    .size()
)

print("\nSaved:", output)
