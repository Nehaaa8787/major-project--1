
import os
import hashlib
import csv
import numpy as np
from PIL import Image

DATASET_PATH = "dataset_cleaned/cotton"
OUTPUT_PATH = "outputs"

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(OUTPUT_PATH, exist_ok=True)

records = []

def get_sha256(path):
    hasher = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()

def get_average_hash(path):
    with Image.open(path) as img:
        img = img.convert("L").resize((8, 8))
        pixels = np.asarray(img, dtype=np.float32)

    return sum(
        (int(bit) << i)
        for i, bit in enumerate((pixels >= pixels.mean()).flatten())
    )

# Collect image information
for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    for filename in os.listdir(class_path):

        if not filename.lower().endswith(EXTENSIONS):
            continue

        path = os.path.join(class_path, filename)

        try:
            records.append({
                "class": class_name,
                "filename": filename,
                "path": path,
                "sha256": get_sha256(path),
                "ahash": get_average_hash(path)
            })

        except Exception as error:
            print("Error:", path, error)

# Group exact duplicates
exact_groups = {}

for record in records:
    exact_groups.setdefault(record["sha256"], []).append(record)

exact_groups = {
    key: group
    for key, group in exact_groups.items()
    if len(group) > 1
}

# Save exact duplicate details
exact_csv = os.path.join(
    OUTPUT_PATH, "exact_duplicates.csv"
)

with open(exact_csv, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Group_ID", "Class", "Filename", "File_Path"
    ])

    for group_number, group in enumerate(exact_groups.values(), 1):

        for item in group:
            writer.writerow([
                group_number,
                item["class"],
                item["filename"],
                item["path"]
            ])

# Detect visually similar candidates
similar_pairs = []

for i in range(len(records)):

    for j in range(i + 1, len(records)):

        first = records[i]
        second = records[j]

        if first["sha256"] == second["sha256"]:
            continue

        distance = (
            first["ahash"] ^ second["ahash"]
        ).bit_count()

        if distance <= 5:

            similar_pairs.append({
                "image_1": first["path"],
                "class_1": first["class"],
                "image_2": second["path"],
                "class_2": second["class"],
                "distance": distance
            })

# Save similar candidates
similar_csv = os.path.join(
    OUTPUT_PATH, "cleaned_similar_image_candidates.csv"
)

with open(similar_csv, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_1", "class_1",
            "image_2", "class_2", "distance"
        ]
    )

    writer.writeheader()
    writer.writerows(similar_pairs)

# Calculate summary
duplicate_image_count = sum(
    len(group) for group in exact_groups.values()
)

extra_copies = sum(
    len(group) - 1 for group in exact_groups.values()
)

cross_class_groups = sum(
    len(set(item["class"] for item in group)) > 1
    for group in exact_groups.values()
)

print("\n====================================")
print("DUPLICATE DETECTION SUMMARY")
print("====================================")

print("Total images checked:", len(records))
print("Exact duplicate groups:", len(exact_groups))
print("Images involved in exact duplicates:", duplicate_image_count)
print("Extra identical copies:", extra_copies)
print("Cross-class duplicate groups:", cross_class_groups)
print("Potentially similar pairs:", len(similar_pairs))

print("\nDetailed reports saved:")

print("1.", exact_csv)
print("2.", similar_csv)

print("\nDUPLICATE DETECTION COMPLETED!")