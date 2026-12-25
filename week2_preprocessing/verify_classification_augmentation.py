from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent
augmented_folder = project_folder / "augmented_train_only" / "classification"
manifest_path = project_folder / "final_split_manifest.csv"

df = pd.read_csv(manifest_path)

train_df = df[
    (df["task"] == "classification") &
    (df["new_split"] == "train")
]

validation_df = df[
    (df["task"] == "classification") &
    (df["new_split"] == "validation")
]

test_df = df[
    (df["task"] == "classification") &
    (df["new_split"] == "test")
]

suffixes = ("_rot-10", "_rot10", "_flip")

augmented_files = list(augmented_folder.rglob("*.jpg"))

variants = {}
unexpected = []

for file in augmented_files:
    suffix = next(
        (s for s in suffixes if file.stem.endswith(s)),
        None
    )

    if suffix is None:
        unexpected.append(file.name)
        continue

    original_stem = file.stem[:-len(suffix)]
    variants.setdefault(original_stem, set()).add(suffix)

expected_train = set(train_df["filename"].map(
    lambda x: Path(x).stem
))

validation_stems = set(validation_df["filename"].map(
    lambda x: Path(x).stem
))

test_stems = set(test_df["filename"].map(
    lambda x: Path(x).stem
))

augmented_stems = set(variants)

missing = expected_train - augmented_stems
unexpected_sources = augmented_stems - expected_train

incomplete = {
    name: sorted(set(suffixes) - found)
    for name, found in variants.items()
    if len(found) != 3
}

print("========== CLASSIFICATION AUGMENTATION VERIFICATION ==========")
print("Original training images:", len(expected_train))
print("Augmented images:", len(augmented_files))
print("Original images augmented:", len(augmented_stems))
print("Expected augmented images:", len(expected_train) * 3)
print("Missing training images:", len(missing))
print("Unexpected source images:", len(unexpected_sources))
print("Incomplete augmentation groups:", len(incomplete))
print("Unexpected filenames:", len(unexpected))

print("\n========== SPLIT LEAKAGE CHECK ==========")
print("Validation images found:",
      len(augmented_stems & validation_stems))
print("Test images found:",
      len(augmented_stems & test_stems))

if missing:
    print("Missing examples:", list(missing)[:5])

if unexpected_sources:
    print("Unexpected source examples:", list(unexpected_sources)[:5])

if incomplete:
    print("Incomplete examples:", list(incomplete.items())[:5])

if unexpected:
    print("Unexpected filename examples:", unexpected[:5])