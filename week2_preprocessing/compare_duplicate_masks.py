from pathlib import Path
import pandas as pd
import cv2
import numpy as np

project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

manifest = pd.read_excel(dataset / "manifest.xlsx")

images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False)
]

masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True)
]

classification = manifest[
    (manifest["task"] == "classification") &
    (manifest["is_mask"] == False)
]

# Find duplicate MRI hashes across train and test
train_hashes = set(
    classification.loc[
        classification["split"] == "train", "sha256"
    ]
)

test_hashes = set(
    classification.loc[
        classification["split"] == "test", "sha256"
    ]
)

overlap = train_hashes.intersection(test_hashes)

results = []

for image_hash in overlap:

    group = classification[
        classification["sha256"] == image_hash
    ]

    train_files = group[group["split"] == "train"]["filename"].tolist()
    test_files = group[group["split"] == "test"]["filename"].tolist()

    if not train_files or not test_files:
        continue

    train_name = train_files[0]
    test_name = test_files[0]

    def get_mask(filename):

        image_row = images[images["filename"] == filename]

        if image_row.empty:
            return None

        linked_path = image_row.iloc[0]["relative_path"]

        mask_row = masks[
            masks["linked_image"] == linked_path
        ]

        if mask_row.empty:
            return None

        mask_path = dataset / mask_row.iloc[0]["relative_path"]

        return cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    train_mask = get_mask(train_name)
    test_mask = get_mask(test_name)

    if train_mask is None or test_mask is None:
        continue

    if train_mask.shape != test_mask.shape:
        continue

    different_pixels = int(
        np.count_nonzero(train_mask != test_mask)
    )

    intersection = np.count_nonzero(
        (train_mask > 0) & (test_mask > 0)
    )

    union = np.count_nonzero(
        (train_mask > 0) | (test_mask > 0)
    )

    iou = intersection / union if union else 1.0

    results.append({
        "MRI_hash": image_hash,
        "Training_MRI": train_name,
        "Testing_MRI": test_name,
        "Different_pixels": different_pixels,
        "Mask_IoU": round(iou, 4),
        "Masks_identical": different_pixels == 0
    })

report = pd.DataFrame(results)

output = folder / "mask_comparison_report.csv"
report.to_csv(output, index=False)

print("\n========== MASK COMPARISON ==========")
print(report.to_string(index=False))
print("\nGroups compared:", len(report))
print("Identical masks:", int(report["Masks_identical"].sum()))
print("Different masks:", int((~report["Masks_identical"]).sum()))
print("Report saved to:", output)