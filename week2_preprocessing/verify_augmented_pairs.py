from pathlib import Path

folder = Path(__file__).resolve().parent / "augmented_train_only"

images_folder = folder / "segmentation" / "images"
masks_folder = folder / "segmentation" / "masks"

suffixes = ("_rot-10", "_rot10", "_flip")

image_files = list(images_folder.glob("*.jpg"))
mask_files = list(masks_folder.glob("*.png"))

matched = 0
missing = []
unexpected = []
variants = {}

expected_masks = set()

for image in image_files:
    stem = image.stem

    suffix = next(
        (s for s in suffixes if stem.endswith(s)),
        None
    )

    if suffix is None:
        unexpected.append(image.name)
        continue

    original_stem = stem[:-len(suffix)]
    expected_mask = f"{original_stem}{suffix}.png"

    expected_masks.add(expected_mask)
    variants.setdefault(original_stem, set()).add(suffix)

    if (masks_folder / expected_mask).exists():
        matched += 1
    else:
        missing.append(expected_mask)

extra_masks = sorted(
    {mask.name for mask in mask_files} - expected_masks
)

incomplete = {
    name: sorted(set(suffixes) - found)
    for name, found in variants.items()
    if len(found) != 3
}

print("========== AUGMENTED PAIR VERIFICATION ==========")
print("MRI images:", len(image_files))
print("Masks:", len(mask_files))
print("Matched MRI-mask pairs:", matched)
print("Missing masks:", len(missing))
print("Extra masks:", len(extra_masks))
print("Unexpected image filenames:", len(unexpected))
print("Original MRI images with all 3 variants:", 
      len(variants) - len(incomplete))
print("Incomplete augmentation groups:", len(incomplete))

if missing:
    print("Missing examples:", missing[:5])

if extra_masks:
    print("Extra mask examples:", extra_masks[:5])

if unexpected:
    print("Unexpected image examples:", unexpected[:5])

import pandas as pd

manifest_path = Path(__file__).resolve().parent / "final_split_manifest.csv"
df = pd.read_csv(manifest_path)

seg_train = df[
    (df["task"] == "segmentation") &
    (df["new_split"] == "train") &
    (~df["is_mask"])
]

seg_validation = df[
    (df["task"] == "segmentation") &
    (df["new_split"] == "validation") &
    (~df["is_mask"])
]

seg_test = df[
    (df["task"] == "segmentation") &
    (df["new_split"] == "test") &
    (~df["is_mask"])
]

augmented_stems = {
    image.stem.rsplit("_", 1)[0]
    for image in image_files
}

validation_stems = {
    Path(path).stem for path in seg_validation["filename"]
}

test_stems = {
    Path(path).stem for path in seg_test["filename"]
}

print("\n========== SPLIT LEAKAGE CHECK ==========")
print("Validation images found in augmentation:",
      len(augmented_stems & validation_stems))
print("Test images found in augmentation:",
      len(augmented_stems & test_stems))