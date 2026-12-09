import os
import csv
from PIL import Image, ImageOps
import imagehash

FOLDER = "pmd_candidates_clean"
OUTPUT = "pmd_near_duplicates.csv"

images = sorted([
    f for f in os.listdir(FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
])

print("Images to inspect:", len(images))

hashes = {}

for filename in images:
    path = os.path.join(FOLDER, filename)

    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            hashes[filename] = imagehash.phash(img)

    except Exception as e:
        print("Could not process:", filename, e)

pairs = []

names = list(hashes.keys())

for i in range(len(names)):
    for j in range(i + 1, len(names)):

        distance = hashes[names[i]] - hashes[names[j]]

        if distance <= 5:
            pairs.append([
                names[i],
                names[j],
                distance
            ])

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Image 1",
        "Image 2",
        "Hash Distance"
    ])
    writer.writerows(pairs)

print("\n========== RESULTS ==========")
print("Images processed:", len(hashes))
print("Potential duplicate pairs:", len(pairs))
print("Report saved:", OUTPUT)
print("Original images were not modified.")