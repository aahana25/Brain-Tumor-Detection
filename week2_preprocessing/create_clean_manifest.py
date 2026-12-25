from pathlib import Path
import pandas as pd

project = Path("D:/Brain Tumor Detection_Brainy Beam")
dataset = project / "brisc2025"
folder = project / "week2_preprocessing"

manifest = pd.read_excel(dataset / "manifest.xlsx")
exclude = pd.read_csv(folder / "training_images_to_review.csv")

excluded_names = set(exclude["filename"])

# Find linked segmentation MRI records
seg_images = manifest[
    (manifest["task"] == "segmentation") &
    (~manifest["is_mask"])
]

excluded_seg_images = seg_images[
    seg_images["filename"].isin(excluded_names)
]

# Get their image paths
excluded_paths = set(excluded_seg_images["relative_path"])

# Find linked segmentation masks
excluded_masks = manifest[
    (manifest["task"] == "segmentation") &
    (manifest["is_mask"]) &
    (manifest["linked_image"].isin(excluded_paths))
]

# Remove classification images, segmentation images and masks
clean = manifest[
    ~(
        manifest["filename"].isin(excluded_names) |
        manifest["relative_path"].isin(set(excluded_masks["relative_path"]))
    )
].copy()

output = folder / "clean_manifest.csv"
clean.to_csv(output, index=False)

print("Original records:", len(manifest))
print("Classification records excluded:", len(exclude))
print("Segmentation MRI records excluded:", len(excluded_seg_images))
print("Segmentation masks excluded:", len(excluded_masks))
print("Remaining records:", len(clean))
print("Saved:", output)