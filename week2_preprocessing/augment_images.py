from pathlib import Path
import pandas as pd
import cv2

project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

output = folder / "augmented_train_only"
manifest = pd.read_csv(folder / "final_split_manifest.csv")

SIZE = (256, 256)

versions = [
    ("rot-10", -10, False),
    ("rot10", 10, False),
    ("flip", 0, True)
]


# Apply spatial transformation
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


# Save only augmented variants
def save_versions(image, destination, is_mask=False):

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

        if not cv2.imwrite(str(new_path), augmented):
            raise RuntimeError(f"Cannot save: {new_path}")


# --------------------------------
# 1. CLASSIFICATION AUGMENTATION
# --------------------------------

classification = manifest[
    (manifest["task"] == "classification") &
    (manifest["new_split"] == "train")
]

classification_count = 0

for _, row in classification.iterrows():

    image_path = dataset / row["relative_path"]

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read: {image_path}")

    image = cv2.resize(
        image,
        SIZE,
        interpolation=cv2.INTER_AREA
    )

    destination = (
        output / "classification" /
        row["tumor_label"] /
        row["filename"]
    )

    save_versions(image, destination)

    classification_count += 1


# --------------------------------
# 2. SEGMENTATION AUGMENTATION
# --------------------------------

seg_images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False) &
    (manifest["new_split"] == "train")
]

seg_masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True) &
    (manifest["new_split"] == "train")
]

# Create a dictionary for faster mask matching
mask_lookup = {
    row["linked_image"]: row
    for _, row in seg_masks.iterrows()
}

segmentation_count = 0

for _, image_row in seg_images.iterrows():

    image_path = dataset / image_row["relative_path"]

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    mask_row = mask_lookup.get(
        image_row["relative_path"]
    )

    if mask_row is None:
        raise RuntimeError(
            f"Mask missing: {image_row['filename']}"
        )

    mask_path = dataset / mask_row["relative_path"]

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise RuntimeError(
            f"Cannot read pair: {image_path}"
        )

    if image.shape[:2] != mask.shape[:2]:
        raise RuntimeError(
            f"Dimension mismatch: {image_row['filename']}"
        )

    image = cv2.resize(
        image,
        SIZE,
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask,
        SIZE,
        interpolation=cv2.INTER_NEAREST
    )

    image_destination = (
        output / "segmentation" / "images" /
        image_row["filename"]
    )

    mask_destination = (
        output / "segmentation" / "masks" /
        mask_row["filename"]
    )

    save_versions(
        image,
        image_destination,
        is_mask=False
    )

    save_versions(
        mask,
        mask_destination,
        is_mask=True
    )

    segmentation_count += 1


# --------------------------------
# 3. FINAL RESULTS
# --------------------------------

print("\n========== TRAIN-ONLY AUGMENTATION ==========")

print("Classification originals:", classification_count)
print("Classification variants:", classification_count * 3)

print("Segmentation original pairs:", segmentation_count)
print("Segmentation augmented pairs:", segmentation_count * 3)

print("Image size: 256 x 256")
print("Mask interpolation: Nearest neighbour")
print("Validation images augmented: 0")
print("Test images augmented: 0")

print("Saved in:", output)