
from pathlib import Path
import cv2
import numpy as np

project = Path("D:/Brain Tumor Detection_Brainy Beam")
folder = project / "week2_preprocessing"
processed = folder / "processed"

output = folder / "normalized"

counts = {
    "classification": 0,
    "segmentation": 0
}

def normalize_image(source, destination):

    image = cv2.imread(str(source))

    if image is None:
        print("Could not read:", source)
        return False

    # Convert pixel values to 0–1
    image = image.astype(np.float32) / 255.0

    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination.with_suffix(".npy"), image)

    return True


# Classification images
for source in (processed / "classification").rglob("*.jpg"):

    destination = output / "classification" / source.relative_to(
        processed / "classification"
    )

    if normalize_image(source, destination):
        counts["classification"] += 1


# Segmentation MRI images
for source in (processed / "segmentation" / "images").rglob("*.jpg"):

    destination = output / "segmentation" / "images" / source.relative_to(
        processed / "segmentation" / "images"
    )

    if normalize_image(source, destination):
        counts["segmentation"] += 1


print("\n========== NORMALIZATION COMPLETED ==========")
print("Classification images:", counts["classification"])
print("Segmentation MRI images:", counts["segmentation"])
print("Masks: Not modified")
print("Normalized range: 0–1")
print("Output folder:", output)
