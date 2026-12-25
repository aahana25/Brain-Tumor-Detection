
from pathlib import Path
import pandas as pd
import numpy as np
import cv2

# Project paths
project_folder = Path(__file__).resolve().parent
dataset_folder = project_folder.parent / "brisc2025"
manifest_path = project_folder / "final_split_manifest.csv"

output_folder = project_folder / "normalized_final"

IMAGE_SIZE = (256, 256)

df = pd.read_csv(manifest_path)

# Identify mask records
df["is_mask"] = (
    df["is_mask"].astype(str).str.lower()
    .isin(["true", "1", "yes"])
)

counts = {}

for _, row in df.iterrows():

    task = row["task"]
    split = row["new_split"]
    filename = row["filename"]
    relative_path = row["relative_path"]

    source_path = dataset_folder / relative_path

    if not source_path.exists():
        raise FileNotFoundError(
            f"File not found: {source_path}"
        )

    # Classification images
    if task == "classification":

        image = cv2.imread(
            str(source_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError(f"Cannot read: {source_path}")

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            IMAGE_SIZE,
            interpolation=cv2.INTER_AREA
        )

        image = image.astype(np.float32) / 255.0

        label = row["tumor_label"]

        save_folder = (
            output_folder /
            "classification" /
            split /
            str(label)
        )

        save_folder.mkdir(parents=True, exist_ok=True)

        save_path = save_folder / (
            Path(filename).stem + ".npy"
        )

        np.save(save_path, image)

        key = f"classification_{split}"
        counts[key] = counts.get(key, 0) + 1

    # Segmentation images and masks
    elif task == "segmentation":

        if row["is_mask"]:

            mask = cv2.imread(
                str(source_path),
                cv2.IMREAD_GRAYSCALE
            )

            if mask is None:
                raise ValueError(f"Cannot read: {source_path}")

            mask = cv2.resize(
                mask,
                IMAGE_SIZE,
                interpolation=cv2.INTER_NEAREST
            )

            save_folder = (
                output_folder /
                "segmentation" /
                "masks" /
                split
            )

            save_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            save_path = save_folder / filename

            cv2.imwrite(str(save_path), mask)

            key = f"segmentation_masks_{split}"
            counts[key] = counts.get(key, 0) + 1

        else:

            image = cv2.imread(
                str(source_path),
                cv2.IMREAD_COLOR
            )

            if image is None:
                raise ValueError(f"Cannot read: {source_path}")

            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            image = cv2.resize(
                image,
                IMAGE_SIZE,
                interpolation=cv2.INTER_AREA
            )

            image = image.astype(np.float32) / 255.0

            save_folder = (
                output_folder /
                "segmentation" /
                "images" /
                split
            )

            save_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            save_path = save_folder / (
                Path(filename).stem + ".npy"
            )

            np.save(save_path, image)

            key = f"segmentation_images_{split}"
            counts[key] = counts.get(key, 0) + 1


print("\n========== NORMALIZATION COMPLETED ==========")

for key, value in sorted(counts.items()):
    print(f"{key}: {value}")

print("\nImage size: 256 x 256")
print("Image normalization: Pixel values divided by 255")
print("Image data type: float32")
print("Mask interpolation: Nearest neighbour")
print("Masks: Original pixel labels preserved")
print("Output:", output_folder)
