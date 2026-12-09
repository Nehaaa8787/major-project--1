
import os
import csv
from PIL import Image
import imagehash
from itertools import combinations

DATASET_DIR = "dataset/cotton/bacterial_blight"
OUTPUT_DIR = "outputs"
OUTPUT_CSV = os.path.join(
    OUTPUT_DIR, "bacterial_duplicate_candidates.csv"
)

HASH_THRESHOLD = 6

os.makedirs(OUTPUT_DIR, exist_ok=True)

image_hashes = {}

for filename in os.listdir(DATASET_DIR):
    path = os.path.join(DATASET_DIR, filename)

    try:
        with Image.open(path) as img:
            image_hashes[filename] = imagehash.phash(img.convert("RGB"))
    except Exception as e:
        print(f"Could not process {filename}: {e}")

results = []

for img1, img2 in combinations(image_hashes.keys(), 2):
    distance = image_hashes[img1] - image_hashes[img2]

    if distance <= HASH_THRESHOLD:
        results.append([
            img1,
            img2,
            distance,
            "Needs visual review"
        ])

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Image 1",
        "Image 2",
        "Hash Distance",
        "Review Status"
    ])
    writer.writerows(results)

print("\nBACTERIAL BLIGHT DUPLICATE REVIEW")
print("---------------------------------")
print("Images processed:", len(image_hashes))
print("Similar pairs found:", len(results))
print("Report saved at:", OUTPUT_CSV)
