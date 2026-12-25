
from pathlib import Path
import pandas as pd

# Path to your Week 1 manifest
manifest_path = Path("D:/Brain Tumor Detection_Brainy Beam/brisc2025/manifest.xlsx")

# Read the Excel file
df = pd.read_excel(manifest_path)

# Display column names
print("\nManifest columns:")
print(df.columns.tolist())

# Display first 5 records
print("\nFirst 5 records:")
print(df.head())

print("\nTotal records:", len(df))

print("\nAll manifest columns:")
for col in df.columns:
    print(col)

from pathlib import Path
import pandas as pd

# Load manifest
manifest_path = Path("D:/Brain Tumor Detection_Brainy Beam/brisc2025/manifest.xlsx")
df = pd.read_excel(manifest_path)

# Select MRI images only (exclude segmentation masks)
images = df[
    (df["is_mask"] == False) &
    (df["sha256"].notna())
].copy()

# Find duplicate MRI files using SHA-256
duplicates = images[
    images.duplicated(subset="sha256", keep=False)
].sort_values("sha256")

print("\n========== MRI DUPLICATE AUDIT ==========")

print("\nTotal MRI image records:", len(images))

print("Unique MRI image contents:", images["sha256"].nunique())

print("Duplicate MRI records:", len(duplicates))

print("\nDuplicate images grouped by train/test split:")

if len(duplicates) > 0:
    print(
        duplicates.groupby(["sha256", "split"]).size()
    )

    print("\nDuplicate file details:")
    print(
        duplicates[
            ["filename", "task", "split", "sha256"]
        ].to_string(index=False)
    )
else:
    print("No duplicate MRI images found.")

# Save results
output_path = Path(__file__).parent / "duplicate_mri_report.csv"
duplicates.to_csv(output_path, index=False)

print("\nReport saved to:", output_path)
