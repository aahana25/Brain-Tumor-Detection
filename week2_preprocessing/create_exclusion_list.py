from pathlib import Path
import pandas as pd

folder = Path(__file__).parent

# Load the original Week 1 manifest
manifest = pd.read_excel(
    "D:/Brain Tumor Detection_Brainy Beam/brisc2025/manifest.xlsx"
)

# Select classification MRI images only
images = manifest[
    (manifest["task"] == "classification") &
    (manifest["is_mask"] == False) &
    (manifest["sha256"].notna())
].copy()

# Find hashes present in both train and test
train_hashes = set(
    images.loc[images["split"] == "train", "sha256"]
)

test_hashes = set(
    images.loc[images["split"] == "test", "sha256"]
)

overlap = train_hashes.intersection(test_hashes)

# Keep only the training copies for review
exclude = images[
    (images["split"] == "train") &
    (images["sha256"].isin(overlap))
].copy()

# Save report
output = folder / "training_images_to_review.csv"
exclude.to_csv(output, index=False)

print("Training images to review:", len(exclude))
print("Unique overlapping MRI groups:", len(overlap))
print("Report saved to:", output)