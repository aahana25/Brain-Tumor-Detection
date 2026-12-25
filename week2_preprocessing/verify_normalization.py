
from pathlib import Path
import pandas as pd
import numpy as np
import cv2

project_folder = Path(__file__).resolve().parent
dataset_folder = project_folder.parent / "brisc2025"
manifest_path = project_folder / "final_split_manifest.csv"
normalized = project_folder / "normalized_final"

df = pd.read_csv(manifest_path)

def is_mask(value):
    return str(value).strip().lower() in ["true", "1", "yes"]

mask_df = df[
    (df["task"] == "segmentation") &
    (df["is_mask"].apply(is_mask))
]

print("========== MASK VERIFICATION ==========")

valid_masks = 0
missing_masks = []
mismatched_masks = []

for _, row in mask_df.iterrows():

    original_path = dataset_folder / row["relative_path"]
    normalized_path = (
        normalized / "segmentation" / "masks" /
        row["new_split"] / row["filename"]
    )

    if not original_path.exists() or not normalized_path.exists():
        missing_masks.append(row["filename"])
        continue

    original = cv2.imread(
        str(original_path),
        cv2.IMREAD_GRAYSCALE
    )

    actual = cv2.imread(
        str(normalized_path),
        cv2.IMREAD_GRAYSCALE
    )

    if original is None or actual is None:
        missing_masks.append(row["filename"])
        continue

    expected = cv2.resize(
        original,
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    if actual.shape == (256, 256) and np.array_equal(actual, expected):
        valid_masks += 1
    else:
        mismatched_masks.append(row["filename"])

print("Total masks:", len(mask_df))
print("Correct masks:", valid_masks)
print("Missing masks:", len(missing_masks))
print("Mismatched masks:", len(mismatched_masks))

if missing_masks:
    print("Missing examples:", missing_masks[:5])

if mismatched_masks:
    print("Mismatch examples:", mismatched_masks[:5])

print("\n========== FINAL RESULT ==========")

if valid_masks == len(mask_df):
    print("ALL MASK CHECKS PASSED")
else:
    print("SOME MASK CHECKS FAILED")
