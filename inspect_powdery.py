import os
import math
import hashlib
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_DIR = "JPEGImages - Copy"

OUTPUT_DIR = "outputs/pmd_copy_inspection"

os.makedirs(OUTPUT_DIR, exist_ok=True)

SUPPORTED_FORMATS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

IMAGES_PER_PAGE = 30


# =====================================================
# FIND IMAGES
# =====================================================

if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(
        f"Folder not found: {DATASET_DIR}\n"
        "Make sure JPEGImages is inside your project folder."
    )

image_files = sorted([
    f for f in os.listdir(DATASET_DIR)
    if f.lower().endswith(SUPPORTED_FORMATS)
])

print("\n========== PMD DATASET INSPECTION ==========")

print("Dataset folder:", DATASET_DIR)
print("Total image files:", len(image_files))


# =====================================================
# IMAGE VALIDATION AND METADATA
# =====================================================

valid_images = []
invalid_images = []

dimensions = Counter()
formats = Counter()
hash_map = {}

duplicate_groups = []

for filename in image_files:

    path = os.path.join(DATASET_DIR, filename)

    try:
        with Image.open(path) as image:

            image.verify()

        with Image.open(path) as image:

            width, height = image.size
            image_format = image.format

        valid_images.append(filename)

        dimensions[(width, height)] += 1
        formats[image_format] += 1

        # SHA-256 exact duplicate detection
        with open(path, "rb") as file:
            file_hash = hashlib.sha256(
                file.read()
            ).hexdigest()

        hash_map.setdefault(
            file_hash, []
        ).append(filename)

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        invalid_images.append(filename)


# Identify exact duplicate groups
duplicate_groups = [
    files
    for files in hash_map.values()
    if len(files) > 1
]


# =====================================================
# PRINT SUMMARY
# =====================================================

print("\n========== IMAGE SUMMARY ==========")

print("Valid images:", len(valid_images))
print("Invalid images:", len(invalid_images))

print("\nImage formats:")

for image_format, count in formats.items():
    print(image_format, ":", count)

print("\nMost common dimensions:")

for size, count in dimensions.most_common(10):
    print(f"{size[0]} x {size[1]} : {count} images")

print("\nExact duplicate groups:", len(duplicate_groups))

for group in duplicate_groups:
    print("Duplicate:", group)


# =====================================================
# SAVE INSPECTION REPORT
# =====================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "inspection_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("POWDERY MILDEW DATASET INSPECTION\n")
    file.write("=" * 45 + "\n")

    file.write(f"Total files: {len(image_files)}\n")
    file.write(f"Valid images: {len(valid_images)}\n")
    file.write(f"Invalid images: {len(invalid_images)}\n")

    file.write(
        f"Exact duplicate groups: {len(duplicate_groups)}\n"
    )

    file.write("\nINVALID IMAGES:\n")

    for filename in invalid_images:
        file.write(filename + "\n")

    file.write("\nEXACT DUPLICATES:\n")

    for group in duplicate_groups:
        file.write(str(group) + "\n")


# =====================================================
# CREATE CONTACT SHEETS
# =====================================================

print("\nGenerating contact sheets...")

columns = 5

for page_start in range(
    0,
    len(valid_images),
    IMAGES_PER_PAGE
):

    page_images = valid_images[
        page_start:page_start + IMAGES_PER_PAGE
    ]

    rows = math.ceil(
        len(page_images) / columns
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.2)
    )

    axes = axes.flatten()

    for index, filename in enumerate(page_images):

        path = os.path.join(
            DATASET_DIR,
            filename
        )

        with Image.open(path) as image:
            image = image.convert("RGB")

            axes[index].imshow(image)

        axes[index].set_title(
            filename[:28],
            fontsize=8
        )

        axes[index].axis("off")

    for index in range(
        len(page_images),
        len(axes)
    ):
        axes[index].axis("off")

    fig.suptitle(
        f"Powdery Mildew Dataset - Images "
        f"{page_start + 1} to "
        f"{page_start + len(page_images)}",
        fontsize=15
    )

    plt.tight_layout()

    page_number = (
        page_start // IMAGES_PER_PAGE
    ) + 1

    output_path = os.path.join(
        OUTPUT_DIR,
        f"contact_sheet_{page_number}.jpg"
    )

    plt.savefig(
        output_path,
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)


# =====================================================
# COMPLETION
# =====================================================

print("\n========================================")
print("INSPECTION COMPLETED!")
print("Total files:", len(image_files))
print("Valid images:", len(valid_images))
print("Invalid images:", len(invalid_images))
print("Exact duplicate groups:", len(duplicate_groups))
print("Output folder:", OUTPUT_DIR)
print("========================================")