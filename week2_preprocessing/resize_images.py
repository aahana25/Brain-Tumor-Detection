
from pathlib import Path
import pandas as pd
import cv2

# Project paths
project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

manifest = pd.read_csv(folder / "clean_manifest.csv")

output = folder / "processed"
SIZE = (256, 256)

classification_count = 0
segmentation_image_count = 0
segmentation_mask_count = 0

# ----------------------------------
# 1. PROCESS CLASSIFICATION IMAGES
# ----------------------------------

classification = manifest[
    (manifest["task"] == "classification") &
    (manifest["is_mask"] == False)
]

for _, row in classification.iterrows():

    source = dataset / row["relative_path"].replace("\\", "/")

    destination = (
        output / "classification" /
        row["split"] / row["tumor_label"] /
        row["filename"]
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(source))

    if image is None:
        print("Could not read:", source)
        continue

    resized = cv2.resize(
        image, SIZE,
        interpolation=cv2.INTER_AREA
    )

    cv2.imwrite(str(destination), resized)
    classification_count += 1


# ----------------------------------
# 2. PROCESS SEGMENTATION MRI IMAGES
# ----------------------------------

segmentation_images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False)
]

segmentation_masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True)
]

for _, row in segmentation_images.iterrows():

    source = dataset / row["relative_path"].replace("\\", "/")

    destination = (
        output / "segmentation" / "images" /
        row["split"] / row["filename"]
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(source))

    if image is None:
        print("Could not read:", source)
        continue

    resized = cv2.resize(
        image, SIZE,
        interpolation=cv2.INTER_AREA
    )

    cv2.imwrite(str(destination), resized)
    segmentation_image_count += 1


# ----------------------------------
# 3. PROCESS SEGMENTATION MASKS
# ----------------------------------

for _, row in segmentation_masks.iterrows():

    source = dataset / row["relative_path"].replace("\\", "/")

    destination = (
        output / "segmentation" / "masks" /
        row["split"] / row["filename"]
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    mask = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        print("Could not read mask:", source)
        continue

    resized_mask = cv2.resize(
        mask, SIZE,
        interpolation=cv2.INTER_NEAREST
    )

    cv2.imwrite(str(destination), resized_mask)
    segmentation_mask_count += 1


# ----------------------------------
# 4. DISPLAY RESULTS
# ----------------------------------

print("\n========== RESIZING COMPLETED ==========")

print("Classification images:", classification_count)
print("Segmentation MRI images:", segmentation_image_count)
print("Segmentation masks:", segmentation_mask_count)

print("\nImage size:", SIZE)
print("Output folder:", output)
