from pathlib import Path
import pandas as pd
import cv2
import numpy as np

project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

manifest = pd.read_excel(dataset / "manifest.xlsx")
duplicates = pd.read_csv(folder / "training_images_to_review.csv")

seg_images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False)
]

seg_masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True)
]

results = []

for _, row in duplicates.iterrows():

    filename = row["filename"]

    # Find segmentation MRI
    image_row = seg_images[
        seg_images["filename"] == filename
    ]

    if image_row.empty:
        continue

    image_relative_path = image_row.iloc[0]["relative_path"]

    # Find its linked mask
    mask_row = seg_masks[
        seg_masks["linked_image"] == image_relative_path
    ]

    if mask_row.empty:
        continue

    mask_path = dataset / mask_row.iloc[0]["relative_path"]

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        continue

    results.append({
        "MRI_filename": filename,
        "mask_filename": mask_row.iloc[0]["filename"],
        "mask_pixels": int(np.count_nonzero(mask)),
        "mask_path": str(mask_path)
    })

output = folder / "duplicate_mask_report.csv"

pd.DataFrame(results).to_csv(output, index=False)

print("Training MRI records:", len(duplicates))
print("Segmentation masks found:", len(results))
print("Report saved to:", output)