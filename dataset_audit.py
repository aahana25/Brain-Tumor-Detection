import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

# Load the final dataset manifest
file_path = "brisc2025/manifest.xlsx"

df = pd.read_excel(file_path)

# Display basic information
print("\nDataset loaded successfully!")
print("Total records:", len(df))

print("\nFirst five records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

# Count images in each tumour category
classification_data = df[df["task"] == "classification"]

tumor_counts = classification_data["tumor_label"].value_counts()

print("\nMRI Images by Tumor Category:")
print(tumor_counts)

print("\nTotal Classification Images:", len(classification_data))

# Count training and testing images
split_counts = classification_data["split"].value_counts()

print("\nClassification Images by Dataset Split:")
print(split_counts)
# Analyze segmentation dataset
segmentation_data = df[df["task"] == "segmentation"]

print("\nTotal Segmentation Records:", len(segmentation_data))

print("\nSegmentation Records by Type:")
print(segmentation_data["is_mask"].value_counts())
# Verify MRI image and mask pairing

seg_images = segmentation_data[segmentation_data["is_mask"] == False]

seg_masks = segmentation_data[segmentation_data["is_mask"] == True]

print("\nMRI Images:", len(seg_images))
print("Segmentation Masks:", len(seg_masks))

print("\nMissing Mask Links:", seg_images["linked_image"].isna().sum())
print("Missing Image Links:", seg_masks["linked_image"].isna().sum())

# Inspect MRI image and mask records

print("\nSample MRI Image Records:")
print(seg_images[["filename", "linked_image"]].head())

print("\nSample Segmentation Mask Records:")
print(seg_masks[["filename", "linked_image"]].head())

# Verify all segmentation image-mask pairs

image_names = set(
    seg_images["filename"].str.replace(".jpg", "", regex=False)
)

mask_names = set(
    seg_masks["filename"].str.replace(".png", "", regex=False)
)

matched_pairs = image_names.intersection(mask_names)

print("\nTotal MRI Images:", len(image_names))
print("Total Mask Images:", len(mask_names))
print("Matched Image-Mask Pairs:", len(matched_pairs))
print("Unmatched MRI Images:", len(image_names - mask_names))
print("Unmatched Masks:", len(mask_names - image_names))

# Visual inspection of one training MRI image and its mask

import os

train_path = r"D:\Brain Tumor Detection_Brainy Beam\brisc2025\segmentation_task\train"

images_path = os.path.join(train_path, "images")
masks_path = os.path.join(train_path, "masks")

# Get the first MRI image
image_files = sorted(os.listdir(images_path))

first_image = image_files[0]

# Find its matching mask
image_name = os.path.splitext(first_image)[0]
mask_file = image_name + ".png"

# Read MRI image and mask
image = cv2.imread(os.path.join(images_path, first_image))
mask = cv2.imread(os.path.join(masks_path, mask_file), cv2.IMREAD_GRAYSCALE)

# Display MRI image with segmentation mask overlay

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("\nMRI Image Dimensions:", image.shape)
print("Mask Dimensions:", mask.shape)

if image.shape[:2] == mask.shape[:2]:

    overlay = image_rgb.copy()

    # Highlight the mask region in red
    tumor_region = mask > 0

    overlay[tumor_region] = (
        0.6 * overlay[tumor_region] +
        0.4 * np.array([255, 0, 0])
    ).astype(np.uint8)

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image_rgb)
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Segmentation Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("MRI with Mask Overlay")
    plt.axis("off")

    plt.show()

else:
    print("Image and mask dimensions do not match!")
    # Inspect 5 additional MRI-mask pairs

plt.figure(figsize=(15, 15))

for i in range(1, 6):

    image_file = image_files[i]

    image_name = os.path.splitext(image_file)[0]
    mask_file = image_name + ".png"

    image = cv2.imread(
        os.path.join(images_path, image_file)
    )

    mask = cv2.imread(
        os.path.join(masks_path, mask_file),
        cv2.IMREAD_GRAYSCALE
    )

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Create overlay
    overlay = image_rgb.copy()
    tumor_region = mask > 0

    overlay[tumor_region] = (
        0.6 * overlay[tumor_region] +
        0.4 * np.array([255, 0, 0])
    ).astype(np.uint8)

    # Display MRI
    plt.subplot(5, 3, (i - 1) * 3 + 1)
    plt.imshow(image_rgb)
    plt.title(f"MRI Image {i + 1}")
    plt.axis("off")

    # Display mask
    plt.subplot(5, 3, (i - 1) * 3 + 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Mask")
    plt.axis("off")

    # Display overlay
    plt.subplot(5, 3, (i - 1) * 3 + 3)
    plt.imshow(overlay)
    plt.title("Overlay")
    plt.axis("off")

plt.tight_layout()
plt.show()


# Check dimensions of all segmentation image-mask pairs

dimension_errors = []

for image_file in image_files:

    image_name = os.path.splitext(image_file)[0]
    mask_file = image_name + ".png"

    image_path = os.path.join(images_path, image_file)
    mask_path = os.path.join(masks_path, mask_file)

    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        dimension_errors.append(image_file)
        continue

    if image.shape[:2] != mask.shape[:2]:
        dimension_errors.append(image_file)

print("\nDimension Verification Results")
print("Total MRI images checked:", len(image_files))
print("Dimension or file errors:", len(dimension_errors))
print("Valid image-mask pairs:", len(image_files) - len(dimension_errors))


# Analyze segmentation mask coverage

mask_coverage = []

for image_file in image_files:

    image_name = os.path.splitext(image_file)[0]
    mask_file = image_name + ".png"

    mask_path = os.path.join(masks_path, mask_file)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is not None:
        total_pixels = mask.size
        tumor_pixels = np.count_nonzero(mask)

        coverage = (tumor_pixels / total_pixels) * 100

        mask_coverage.append(coverage)

print("\nMask Coverage Analysis")
print("Masks analyzed:", len(mask_coverage))
print("Average mask coverage:", round(np.mean(mask_coverage), 2), "%")
print("Minimum mask coverage:", round(np.min(mask_coverage), 2), "%")
print("Maximum mask coverage:", round(np.max(mask_coverage), 2), "%")


# Categorize masks by foreground coverage

coverage_array = np.array(mask_coverage)

print("\nMask Coverage Distribution")

print("Below 1%:",
      np.sum(coverage_array < 1))

print("1% to 5%:",
      np.sum((coverage_array >= 1) & (coverage_array < 5)))

print("5% to 10%:",
      np.sum((coverage_array >= 5) & (coverage_array < 10)))

print("10% and above:",
      np.sum(coverage_array >= 10))

# Plot coverage distribution

plt.figure(figsize=(8, 5))
plt.hist(coverage_array, bins=20, edgecolor="black")
plt.xlabel("Mask Coverage (%)")
plt.ylabel("Number of Masks")
plt.title("Distribution of Segmentation Mask Coverage")
plt.show()


# TEST DATASET VERIFICATION

test_path = r"D:\Brain Tumor Detection_Brainy Beam\brisc2025\segmentation_task\test"

test_images_path = os.path.join(test_path, "images")
test_masks_path = os.path.join(test_path, "masks")

test_image_files = sorted(os.listdir(test_images_path))

test_dimension_errors = []
test_mask_coverage = []

for image_file in test_image_files:

    image_name = os.path.splitext(image_file)[0]
    mask_file = image_name + ".png"

    image = cv2.imread(os.path.join(test_images_path, image_file))

    mask = cv2.imread(
        os.path.join(test_masks_path, mask_file),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        test_dimension_errors.append(image_file)
        continue

    if image.shape[:2] != mask.shape[:2]:
        test_dimension_errors.append(image_file)
        continue

    coverage = np.count_nonzero(mask) / mask.size * 100
    test_mask_coverage.append(coverage)

print("\nTEST SEGMENTATION AUDIT")
print("Test images checked:", len(test_image_files))
print("Dimension/file errors:", len(test_dimension_errors))
print("Valid pairs:", len(test_image_files) - len(test_dimension_errors))
print("Masks analyzed:", len(test_mask_coverage))

if test_mask_coverage:
    print("Average mask coverage:",
          round(np.mean(test_mask_coverage), 2), "%")

    
# Check for empty segmentation masks

empty_masks = []

all_mask_files = [
    (images_path, masks_path, image_files),
    (test_images_path, test_masks_path, test_image_files)
]

for img_folder, mask_folder, files in all_mask_files:

    for image_file in files:

        image_name = os.path.splitext(image_file)[0]
        mask_file = image_name + ".png"
        mask_path = os.path.join(mask_folder, mask_file)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is not None and np.count_nonzero(mask) == 0:
            empty_masks.append(mask_file)

print("\nEMPTY MASK VERIFICATION")
print("Total masks checked:", len(image_files) + len(test_image_files))
print("Empty masks found:", len(empty_masks))
print("Non-empty masks:", len(image_files) + len(test_image_files) - len(empty_masks))


# Verify all dataset file paths

dataset_root = r"D:\Brain Tumor Detection_Brainy Beam\brisc2025"

missing_files = []

for relative_path in df["relative_path"]:

    full_path = os.path.join(
        dataset_root,
        relative_path.replace("/", os.sep)
    )

    if not os.path.isfile(full_path):
        missing_files.append(relative_path)

print("\nFILE PATH VERIFICATION")
print("Total manifest records:", len(df))
print("Missing files:", len(missing_files))
print("Existing files:", len(df) - len(missing_files))

if missing_files:
    print("\nFirst 10 missing file paths:")
    print(missing_files[:10])


# Detect duplicate MRI images using SHA256 hashes

classification_data = df[df["task"] == "classification"].copy()

duplicate_images = classification_data[
    classification_data.duplicated(subset=["sha256"], keep=False)
]

print("\nDUPLICATE IMAGE VERIFICATION")
print("Total classification images:", len(classification_data))
print("Records belonging to duplicate groups:", len(duplicate_images))
print("Unique duplicate image hashes:",
      duplicate_images["sha256"].nunique())

print("\nDuplicate images by split:")
print(duplicate_images["split"].value_counts())

print("\nDuplicate images by split and category:")
print(
    duplicate_images.groupby(["split", "tumor_label"]).size()
)


# Check duplicate images across train and test splits

train_hashes = set(
    classification_data[
        classification_data["split"] == "train"
    ]["sha256"]
)

test_hashes = set(
    classification_data[
        classification_data["split"] == "test"
    ]["sha256"]
)

cross_split_duplicates = train_hashes.intersection(test_hashes)

print("\nTRAIN-TEST DUPLICATE CHECK")
print("Unique training hashes:", len(train_hashes))
print("Unique testing hashes:", len(test_hashes))
print("Identical hashes in both splits:",
      len(cross_split_duplicates))

# Display exact duplicate images found in both splits

duplicate_rows = classification_data[
    classification_data["sha256"].isin(cross_split_duplicates)
]

print("\nCROSS-SPLIT DUPLICATE IMAGE DETAILS:")

print(
    duplicate_rows[
        ["filename", "split", "tumor_label", "sha256"]
    ].sort_values("sha256").to_string(index=False)
)


# Check exact duplicate MRI images across segmentation splits

segmentation_images = df[
    (df["task"] == "segmentation") &
    (df["is_mask"] == False)
].copy()

seg_train_hashes = set(
    segmentation_images[
        segmentation_images["split"] == "train"
    ]["sha256"]
)

seg_test_hashes = set(
    segmentation_images[
        segmentation_images["split"] == "test"
    ]["sha256"]
)

seg_cross_duplicates = seg_train_hashes.intersection(
    seg_test_hashes
)

print("\nSEGMENTATION TRAIN-TEST DUPLICATE CHECK")
print("Unique training image hashes:", len(seg_train_hashes))
print("Unique testing image hashes:", len(seg_test_hashes))
print("Identical images in both splits:", len(seg_cross_duplicates))


# Display segmentation cross-split duplicate details

seg_duplicate_rows = segmentation_images[
    segmentation_images["sha256"].isin(seg_cross_duplicates)
]

print("\nSEGMENTATION DUPLICATE IMAGE DETAILS:")

print(
    seg_duplicate_rows[
        ["filename", "split", "sha256"]
    ].sort_values("sha256").to_string(index=False)
)

# Check duplicate segmentation masks across train and test

segmentation_masks = df[
    (df["task"] == "segmentation") &
    (df["is_mask"] == True)
].copy()

train_mask_hashes = set(
    segmentation_masks[
        segmentation_masks["split"] == "train"
    ]["sha256"]
)

test_mask_hashes = set(
    segmentation_masks[
        segmentation_masks["split"] == "test"
    ]["sha256"]
)

mask_duplicates = train_mask_hashes.intersection(
    test_mask_hashes
)

print("\nSEGMENTATION MASK DUPLICATE CHECK")
print("Training mask hashes:", len(train_mask_hashes))
print("Testing mask hashes:", len(test_mask_hashes))
print("Identical masks across splits:", len(mask_duplicates))


# Check whether duplicate MRI images have identical masks

mask_lookup = segmentation_masks.set_index(
    ["split", "filename"]
)["sha256"]

print("\nDUPLICATE MRI AND MASK CONSISTENCY CHECK")

for image_hash in sorted(seg_cross_duplicates):

    duplicate_group = segmentation_images[
        segmentation_images["sha256"] == image_hash
    ]

    mask_hashes = []

    for _, row in duplicate_group.iterrows():
        mask_filename = row["filename"].replace(".jpg", ".png")

        mask_hash = mask_lookup.get(
            (row["split"], mask_filename)
        )

        mask_hashes.append(mask_hash)

    print("\nMRI:", duplicate_group.iloc[0]["filename"])
    print("Corresponding mask hashes:", mask_hashes)
    print("Masks identical:", len(set(mask_hashes)) == 1)


# Compare actual mask pixels for duplicate MRI images

print("\nPIXEL-LEVEL MASK CONSISTENCY CHECK")

for image_hash in sorted(seg_cross_duplicates):

    duplicate_group = segmentation_images[
        segmentation_images["sha256"] == image_hash
    ]

    masks = []

    for _, row in duplicate_group.iterrows():

        mask_filename = row["filename"].replace(".jpg", ".png")

        mask_path = os.path.join(
            test_masks_path if row["split"] == "test" else masks_path,
            mask_filename
        )

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        masks.append(mask)

    reference_mask = masks[0]

    all_identical = all(
        np.array_equal(reference_mask, mask)
        for mask in masks[1:]
    )

    print(
        duplicate_group.iloc[0]["filename"],
        "-> Pixel-identical masks:",
        all_identical
    )


print("\nDETAILED MASK DIFFERENCE ANALYSIS")

for image_hash in sorted(seg_cross_duplicates):

    group = segmentation_images[
        segmentation_images["sha256"] == image_hash
    ]

    loaded_masks = []

    for _, row in group.iterrows():

        mask_filename = row["filename"].replace(".jpg", ".png")

        folder = (
            test_masks_path
            if row["split"] == "test"
            else masks_path
        )

        mask_path = os.path.join(folder, mask_filename)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        loaded_masks.append((row["filename"], mask))

    test_mask = next(
        mask for filename, mask in loaded_masks
        if filename.startswith("brisc2025_test")
    )

    test_binary = test_mask > 0

    for filename, train_mask in loaded_masks:

        if filename.startswith("brisc2025_train"):

            train_binary = train_mask > 0

            intersection = np.logical_and(
                test_binary, train_binary
            ).sum()

            union = np.logical_or(
                test_binary, train_binary
            ).sum()

            iou = intersection / union if union else 1.0

            different_pixels = np.count_nonzero(
                test_mask != train_mask
            )

            print("\nMRI:", filename)
            print("Different pixels:", different_pixels)
            print("Mask IoU:", round(iou, 4))


# Visual comparison of duplicate MRI and their masks

test_name = "brisc2025_test_00352_me_ax_t1.jpg"
train_name = "brisc2025_train_01304_me_ax_t1.jpg"

test_image = cv2.imread(
    os.path.join(test_images_path, test_name)
)

train_image = cv2.imread(
    os.path.join(images_path, train_name)
)

test_mask = cv2.imread(
    os.path.join(test_masks_path, test_name.replace(".jpg", ".png")),
    cv2.IMREAD_GRAYSCALE
)

train_mask = cv2.imread(
    os.path.join(masks_path, train_name.replace(".jpg", ".png")),
    cv2.IMREAD_GRAYSCALE
)

plt.figure(figsize=(14, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
plt.title("Test MRI")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(test_mask, cmap="gray")
plt.title("Test Mask")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cv2.cvtColor(train_image, cv2.COLOR_BGR2RGB))
plt.title("Training MRI")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(train_mask, cmap="gray")
plt.title("Training Mask")
plt.axis("off")

plt.tight_layout()
plt.show()


# Visual comparison of duplicate MRI and segmentation masks

test_name = "brisc2025_test_00825_pi_co_t1.jpg"

train_names = [
    "brisc2025_train_04176_pi_co_t1.jpg",
    "brisc2025_train_04177_pi_co_t1.jpg",
    "brisc2025_train_04178_pi_co_t1.jpg"
]

# Load test MRI and mask
test_image = cv2.imread(
    os.path.join(test_images_path, test_name)
)

test_mask = cv2.imread(
    os.path.join(
        test_masks_path,
        test_name.replace(".jpg", ".png")
    ),
    cv2.IMREAD_GRAYSCALE
)

# Display test MRI and mask
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(test_image, cv2.COLOR_BGR2RGB))
plt.title("Test MRI")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(test_mask, cmap="gray")
plt.title("Test Mask")
plt.axis("off")

plt.tight_layout()
plt.show()



# VISUAL COMPARISON OF DUPLICATE MRI IMAGES AND MASKS
# Test image compared with three training copies

test_name = "brisc2025_test_00825_pi_co_t1.jpg"

train_names = [
    "brisc2025_train_04176_pi_co_t1.jpg",
    "brisc2025_train_04177_pi_co_t1.jpg",
    "brisc2025_train_04178_pi_co_t1.jpg"
]


# Function to display MRI and mask with annotations
def display_mri_mask(image, mask, image_title, mask_title):

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    plt.figure(figsize=(16, 7))

    # Display MRI
    plt.subplot(1, 2, 1)
    plt.imshow(image_rgb)
    plt.title(image_title, fontsize=14)
    plt.axis("off")

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)

        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            plt.annotate(
                "Annotated region",
                xy=(cx, cy),
                xytext=(cx + 40, cy - 100),
                color="yellow",
                fontsize=12,
                fontweight="bold",
                arrowprops=dict(
                    arrowstyle="->",
                    color="yellow",
                    lw=2
                )
            )

    # Display mask
    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title(mask_title, fontsize=14)
    plt.axis("off")

    if contours and M["m00"] != 0:
        plt.annotate(
            "Annotated region",
            xy=(cx, cy),
            xytext=(cx + 40, cy - 100),
            color="red",
            fontsize=12,
            fontweight="bold",
            arrowprops=dict(
                arrowstyle="->",
                color="red",
                lw=2
            )
        )

    plt.figtext(
        0.5, 0.02,
        "MRI = Original scan | White = Annotated region | Black = Unmarked area",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.show()


# Load test MRI and mask
test_image = cv2.imread(
    os.path.join(test_images_path, test_name)
)

test_mask = cv2.imread(
    os.path.join(
        test_masks_path,
        test_name.replace(".jpg", ".png")
    ),
    cv2.IMREAD_GRAYSCALE
)

# Display test pair
display_mri_mask(
    test_image,
    test_mask,
    "TEST MRI",
    "TEST SEGMENTATION MASK"
)


# Compare all three training copies
for train_name in train_names:

    train_image = cv2.imread(
        os.path.join(images_path, train_name)
    )

    train_mask = cv2.imread(
        os.path.join(
            masks_path,
            train_name.replace(".jpg", ".png")
        ),
        cv2.IMREAD_GRAYSCALE
    )

    # Calculate IoU
    test_binary = test_mask > 0
    train_binary = train_mask > 0

    intersection = np.logical_and(
        test_binary, train_binary
    ).sum()

    union = np.logical_or(
        test_binary, train_binary
    ).sum()

    iou = intersection / union if union else 1.0

    different_pixels = np.count_nonzero(
        test_mask != train_mask
    )

    print("\nTraining MRI:", train_name)
    print("Different pixels:", different_pixels)
    print("Mask IoU:", round(iou, 4))

    # Display training pair
    display_mri_mask(
        train_image,
        train_mask,
        "TRAINING MRI",
        "TRAINING SEGMENTATION MASK"
    )
