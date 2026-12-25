from pathlib import Path
import pandas as pd

df = pd.read_csv(
    Path(__file__).resolve().parent / "final_split_manifest.csv"
)

seg = df[df["task"] == "segmentation"].copy()

images = seg[seg["is_mask"] == False]
masks = seg[seg["is_mask"] == True]

image_splits = dict(zip(images["filename"], images["new_split"]))

matched = 0
missing = 0
wrong_split = 0

for _, mask in masks.iterrows():
    linked_name = Path(str(mask["linked_image"])).name

    if linked_name not in image_splits:
        missing += 1
    elif image_splits[linked_name] != mask["new_split"]:
        wrong_split += 1
    else:
        matched += 1

print("========== MASK LINK VERIFICATION ==========")
print("MRI images:", len(images))
print("Masks:", len(masks))
print("Correctly matched:", matched)
print("Missing MRI links:", missing)
print("Wrong split pairs:", wrong_split)