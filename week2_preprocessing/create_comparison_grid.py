
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

project = Path("D:/Brain Tumor Detection_Brainy Beam")
folder = project / "week2_preprocessing"
dataset = project / "brisc2025"

processed = folder / "processed"
normalized = folder / "normalized"
augmented = folder / "augmented"

output = folder / "comparison_grids"
output.mkdir(exist_ok=True)


# --------------------------------
# 1. CLASSIFICATION COMPARISON
# --------------------------------

original_path = next(
    (dataset / "classification_task" / "train").rglob("*.jpg")
)

resized_path = next(
    (processed / "classification" / "train").rglob("*.jpg")
)

normalized_path = (
    normalized / "classification" /
    resized_path.relative_to(processed / "classification")
).with_suffix(".npy")

augmented_path = (
    augmented / "classification" / "train" /
    resized_path.relative_to(processed / "classification" / "train")
).with_name(resized_path.stem + "_rot10.jpg")


original = cv2.imread(str(original_path))
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

resized = cv2.imread(str(resized_path))
resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

normal = np.load(normalized_path)

aug = cv2.imread(str(augmented_path))
aug = cv2.cvtColor(aug, cv2.COLOR_BGR2RGB)


fig, axes = plt.subplots(1, 4, figsize=(16, 5))

images = [
    (original, "Original MRI"),
    (resized, "Resized 256x256"),
    (normal, "Normalized 0-1"),
    (aug, "Augmented MRI")
]

for ax, (image, title) in zip(axes, images):

    ax.imshow(image)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig(output / "classification_comparison.png", dpi=200)
plt.close()


# --------------------------------
# 2. SEGMENTATION COMPARISON
# --------------------------------

manifest = __import__("pandas").read_csv(
    folder / "clean_manifest.csv"
)

seg_images = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == False) &
    (manifest["split"] == "train")
]

row = seg_images.iloc[0]

mask_row = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"] == True) &
    (manifest["linked_image"] == row["relative_path"])
].iloc[0]

original_mri = cv2.imread(
    str(dataset / row["relative_path"])
)

original_mask = cv2.imread(
    str(dataset / mask_row["relative_path"]),
    cv2.IMREAD_GRAYSCALE
)

resized_mri_path = (
    processed / "segmentation" / "images" /
    "train" / row["filename"]
)

resized_mask_path = (
    processed / "segmentation" / "masks" /
    "train" / mask_row["filename"]
)

resized_mri = cv2.imread(str(resized_mri_path))
resized_mask = cv2.imread(
    str(resized_mask_path),
    cv2.IMREAD_GRAYSCALE
)

aug_mri_path = (
    augmented / "segmentation" / "images" /
    (row["filename"].replace(".jpg", "_rot10.jpg"))
)

aug_mask_path = (
    augmented / "segmentation" / "masks" /
    (mask_row["filename"].replace(".png", "_rot10.png"))
)

aug_mri = cv2.imread(str(aug_mri_path))
aug_mask = cv2.imread(
    str(aug_mask_path),
    cv2.IMREAD_GRAYSCALE
)

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

axes[0, 0].imshow(cv2.cvtColor(original_mri, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Original MRI")

axes[0, 1].imshow(cv2.cvtColor(resized_mri, cv2.COLOR_BGR2RGB))
axes[0, 1].set_title("Resized MRI")

axes[0, 2].imshow(cv2.cvtColor(aug_mri, cv2.COLOR_BGR2RGB))
axes[0, 2].set_title("Augmented MRI")

axes[1, 0].imshow(original_mask, cmap="gray")
axes[1, 0].set_title("Original Mask")

axes[1, 1].imshow(resized_mask, cmap="gray")
axes[1, 1].set_title("Resized Mask")

axes[1, 2].imshow(aug_mask, cmap="gray")
axes[1, 2].set_title("Augmented Mask")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig(output / "segmentation_comparison.png", dpi=200)
plt.close()

print("\n========== COMPARISON GRIDS CREATED ==========")
print("1. classification_comparison.png")
print("2. segmentation_comparison.png")
print("Saved in:", output)
