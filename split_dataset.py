
import random
import shutil
from pathlib import Path

SOURCE_DIR = Path("dataset_final/cotton")
OUTPUT_DIR = Path("dataset_final_split")

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(SEED)

if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE_DIR}")

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists. "
        "Rename or remove it before creating a new split."
    )

classes = sorted(
    folder.name for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
)

if len(classes) != 8:
    raise ValueError(f"Expected 8 classes, found {len(classes)}")

splits = ["train", "val", "test"]

for split in splits:
    for class_name in classes:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True, exist_ok=True
        )

summary = {}

for class_name in classes:
    files = [
        f for f in (SOURCE_DIR / class_name).iterdir()
        if f.is_file() and f.suffix.lower() in EXTENSIONS
    ]

    random.shuffle(files)

    n = len(files)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    split_files = {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:]
    }

    summary[class_name] = {}

    for split, images in split_files.items():
        for image in images:
            shutil.copy2(
                image,
                OUTPUT_DIR / split / class_name / image.name
            )

        summary[class_name][split] = len(images)

print("\n========== DATASET SPLIT SUMMARY ==========")

for class_name, counts in summary.items():
    print(f"\n{class_name}")
    for split, count in counts.items():
        print(f"{split}: {count}")
    print("Total:", sum(counts.values()))

print("\n========== FINAL TOTALS ==========")

for split in splits:
    total = sum(
        summary[c][split] for c in classes
    )
    print(f"{split}: {total} images")

print("\nDATASET SPLITTING COMPLETED!")
print("Saved in:", OUTPUT_DIR)
