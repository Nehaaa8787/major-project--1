
import random
import shutil
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# =====================================================
# CONFIGURATION
# =====================================================

SOURCE_DIR = Path("dataset_final/cotton")

# New folder: previous dataset split remains untouched
OUTPUT_DIR = Path("dataset_7class_updated_split")

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPECTED_CLASSES = 7

random.seed(SEED)


# =====================================================
# VALIDATE CONFIGURATION
# =====================================================

if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found: {SOURCE_DIR}"
    )

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists.\n"
        "Rename it or choose another output folder. "
        "No existing files have been modified."
    )

if abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) > 1e-6:
    raise ValueError("Split ratios must add up to 1.0")


# =====================================================
# FIND CLASSES
# =====================================================

classes = sorted(
    folder.name
    for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
)

if len(classes) != EXPECTED_CLASSES:
    raise ValueError(
        f"Expected {EXPECTED_CLASSES} classes, "
        f"but found {len(classes)}: {classes}"
    )

print("\n========== DATASET SPLITTING ==========")

print("Source:", SOURCE_DIR)
print("Output:", OUTPUT_DIR)
print("Classes:", len(classes))


# =====================================================
# CREATE OUTPUT DIRECTORIES
# =====================================================

splits = ["train", "val", "test"]

for split in splits:
    for class_name in classes:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )


# =====================================================
# VALIDATE AND SPLIT IMAGES
# =====================================================

summary = {}
invalid_images = []

for class_name in classes:

    class_path = SOURCE_DIR / class_name

    files = sorted([
        f for f in class_path.iterdir()
        if f.is_file()
        and f.suffix.lower() in EXTENSIONS
    ])

    valid_files = []

    for image_path in files:

        try:
            with Image.open(image_path) as image:
                image.verify()

            valid_files.append(image_path)

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ):
            invalid_images.append(
                str(image_path)
            )

    if len(valid_files) < 3:
        raise ValueError(
            f"Not enough valid images in {class_name}"
        )

    random.shuffle(valid_files)

    n = len(valid_files)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    split_files = {
        "train": valid_files[:train_end],
        "val": valid_files[train_end:val_end],
        "test": valid_files[val_end:]
    }

    summary[class_name] = {}

    for split, images in split_files.items():

        destination = OUTPUT_DIR / split / class_name

        for image_path in images:

            shutil.copy2(
                image_path,
                destination / image_path.name
            )

        summary[class_name][split] = len(images)


# =====================================================
# PRINT CLASS-WISE SUMMARY
# =====================================================

print("\n========== CLASS-WISE SUMMARY ==========")

for class_name, counts in summary.items():

    print(f"\n{class_name}")

    for split in splits:
        print(f"{split}: {counts[split]}")

    total = sum(counts.values())

    print("Total:", total)


# =====================================================
# PRINT FINAL TOTALS
# =====================================================

print("\n========== FINAL DATASET TOTALS ==========")

grand_total = 0

for split in splits:

    total = sum(
        summary[class_name][split]
        for class_name in classes
    )

    grand_total += total

    print(f"{split}: {total} images")

print("Total valid images:", grand_total)

print("\nInvalid images:", len(invalid_images))

if invalid_images:
    print("\nInvalid image files:")

    for filename in invalid_images:
        print(filename)


# =====================================================
# SAVE SPLIT REPORT
# =====================================================

report_path = OUTPUT_DIR / "split_summary.txt"

with open(report_path, "w", encoding="utf-8") as report:

    report.write("SEVEN-CLASS DATASET SPLIT SUMMARY\n")
    report.write("=" * 45 + "\n\n")

    for class_name, counts in summary.items():

        report.write(f"\n{class_name}\n")

        for split in splits:
            report.write(
                f"{split}: {counts[split]}\n"
            )

    report.write("\nFINAL TOTALS\n")

    for split in splits:

        total = sum(
            summary[class_name][split]
            for class_name in classes
        )

        report.write(f"{split}: {total}\n")

    report.write(
        f"\nTotal valid images: {grand_total}\n"
    )

    report.write(
        f"Invalid images: {len(invalid_images)}\n"
    )


# =====================================================
# COMPLETION
# =====================================================

print("\n========================================")
print("DATASET SPLITTING COMPLETED!")
print("Total images:", grand_total)
print("Output folder:", OUTPUT_DIR)
print("Report:", report_path)
print("========================================")
