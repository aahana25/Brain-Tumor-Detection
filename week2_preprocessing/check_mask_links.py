import pandas as pd

df = pd.read_csv("week2_preprocessing/clean_manifest.csv")

masks = df[
    (df["task"] == "segmentation") &
    (df["is_mask"] == True)
]

images = df[
    (df["task"] == "segmentation") &
    (df["is_mask"] == False)
]

print("Sample MRI filenames:")
print(images["filename"].head(5).to_list())

print("\nSample mask filenames:")
print(masks["filename"].head(5).to_list())

print("\nSample linked_image values:")
print(masks["linked_image"].head(5).to_list())