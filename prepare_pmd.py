import os
import csv
import shutil
import hashlib
from collections import defaultdict
from PIL import Image, ImageOps

# ==========================================
# CONFIGURATION
# ==========================================

SOURCE_FOLDERS = ["JPEGImages", "PMD"]

OUTPUT_DIR = "pmd_candidates_clean"

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(OUTPUT_DIR, exist_ok=True)

exact_hashes = defaultdict(list)
valid_images = []
invalid_images = []

# ==========================================
# SCAN AND FIND EXACT DUPLICATES
# ==========================================

print("\nScanning image collections...")

for folder in SOURCE_FOLDERS:

    if not os.path.isdir(folder):
        print("Folder missing:", folder)
        continue

    for filename in sorted(os.listdir(folder)):

        if not filename.lower().endswith(EXTENSIONS):
            continue

        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as img:
                img.verify()

            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()

            exact_hashes[digest].append(path)
            valid_images.append(path)

        except Exception:
            invalid_images.append(path)


# ==========================================
# COPY UNIQUE IMAGES
# ==========================================

print("\nPreparing unique image collection...")

unique_count = 0
duplicate_records = []

for digest, paths in exact_hashes.items():

    # Keep one original copy
    selected_path = paths[0]

    filename = os.path.basename(selected_path)

    # Avoid filename collisions
    output_name = filename
    counter = 1

    while os.path.exists(
        os.path.join(OUTPUT_DIR, output_name)
    ):
        name, ext = os.path.splitext(filename)
        output_name = f"{name}_{counter}{ext}"
        counter += 1

    shutil.copy2(
        selected_path,
        os.path.join(OUTPUT_DIR, output_name)
    )

    unique_count += 1

    # Record other exact copies
    for duplicate_path in paths[1:]:

        duplicate_records.append([
            selected_path,
            duplicate_path
        ])


# ==========================================
# SAVE EXACT DUPLICATE REPORT
# ==========================================

with open(
    "pmd_exact_duplicates.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Kept Image",
        "Exact Duplicate"
    ])

    writer.writerows(duplicate_records)


# ==========================================
# SAVE INVALID IMAGE REPORT
# ==========================================

with open(
    "pmd_invalid_images.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(["Invalid Image"])

    for path in invalid_images:
        writer.writerow([path])


# ==========================================
# COMPLETION
# ==========================================

print("\n========== PMD PREPARATION REPORT ==========")

print("Total valid source images:", len(valid_images))
print("Unique exact images copied:", unique_count)
print("Exact duplicate copies:", len(duplicate_records))
print("Invalid images:", len(invalid_images))

print("\nOutput folder:", OUTPUT_DIR)
print("Duplicate report: pmd_exact_duplicates.csv")
print("Invalid report: pmd_invalid_images.csv")

print("\nOriginal folders were NOT modified.")
print("No near-duplicates were automatically removed.")
print("Plant species and disease labels are NOT yet verified.")

print("\nPreparation completed!")