
from pathlib import Path
import pandas as pd
import cv2

project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

processed = folder / "processed"
output = folder / "augmented"

SIZE = (256, 256)


# Apply identical spatial transformations
def transform(image, angle, flip, is_mask=False):

    height, width = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2),
        angle,
        1.0
    )

    interpolation = (
        cv2.INTER_NEAREST if is_mask
        else cv2.INTER_LINEAR
    )

    result = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    if flip:
        result = cv2.flip(result, 1)

    return result


# Save original and augmented images
def save_versions(image, destination, is_mask=False):

    destination.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(destination), image)

    versions = [
        ("rot-10", -10, False),
        ("rot10", 10, False),
        ("flip", 0, True)
    ]

    for suffix, angle, flip in versions:

        augmented = transform(
            image,
            angle,
            flip,
            is_mask
        )

        new_path = destination.with_name(
            f"{destination.stem}_{suffix}{destination.suffix}"
        )

        cv2.imwrite(str(new_path), augmented)


# --------------------------------
# 1. CLASSIFICATION AUGMENTATION
# --------------------------------

classification_folder = processed / "classification" / "train"

classification_count = 0

for source in classification_folder.rglob("*.jpg"):

    image = cv2.imread(str(source))

    if image is None:
        continue

    relative = source.relative_to(classification_folder)

    destination = output / "classification" / "train" / relative

    save_versions(image, destination)

    classification_count += 1


# --------------------------------
# 2. SEGMENTATION IMAGE-MASK PAIRS
# --------------------------------

manifest = pd.read_csv(folder / "clean_manifest.csv")

seg_images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False) &
    (manifest["split"] == "train")
]

seg_masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True) &
    (manifest["split"] == "train")
]

segmentation_count = 0

for _, image_row in seg_images.iterrows():

    image = cv2.imread(
        str(dataset / image_row["relative_path"]),
        cv2.IMREAD_COLOR
    )

    if image is None:
        continue

    # Find the exact linked mask
    mask_row = seg_masks[
        seg_masks["linked_image"] == image_row["relative_path"]
    ]

    if mask_row.empty:
        print("Mask missing:", image_row["filename"])
        continue

    mask_path = dataset / mask_row.iloc[0]["relative_path"]

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        print("Cannot read mask:", mask_path)
        continue

    if image.shape[:2] != mask.shape[:2]:
        print("Dimension mismatch:", image_row["filename"])
        continue

    # Resize both to the same dimensions
    image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, SIZE, interpolation=cv2.INTER_NEAREST)

    image_destination = (
        output / "segmentation" / "images" /
        image_row["filename"]
    )

    mask_destination = (
        output / "segmentation" / "masks" /
        mask_row.iloc[0]["filename"]
    )

    # Same transformations are applied to both
    save_versions(image, image_destination, is_mask=False)
    save_versions(mask, mask_destination, is_mask=True)

    segmentation_count += 1


print("\n========== CORRECTED AUGMENTATION ==========")
print("Classification training images:", classification_count)
print("Segmentation MRI-mask pairs:", segmentation_count)
print("Augmentations per image: 3")
print("Mask interpolation: Nearest neighbour")
print("Test images: Not modified")
print("Output folder:", output)
