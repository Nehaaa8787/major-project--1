
import os
import csv
import shutil

SOURCE = "dataset_cleaned/cotton"
OUTPUT = "dataset_final/cotton"
DUPLICATE_CSV = "outputs/exact_duplicates.csv"

os.makedirs(OUTPUT, exist_ok=True)

# Collect files that belong to exact duplicate groups
excluded = set()

with open(DUPLICATE_CSV, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        path = os.path.normcase(
            os.path.normpath(row["File_Path"])
        )
        excluded.add(path)

total_copied = 0

for class_name in os.listdir(SOURCE):

    source_class = os.path.join(SOURCE, class_name)
    output_class = os.path.join(OUTPUT, class_name)

    if not os.path.isdir(source_class):
        continue

    os.makedirs(output_class, exist_ok=True)

    for filename in os.listdir(source_class):

        source_path = os.path.join(source_class, filename)

        if not os.path.isfile(source_path):
            continue

        normalized = os.path.normcase(
            os.path.normpath(source_path)
        )

        if normalized in excluded:
            continue

        shutil.copy2(
            source_path,
            os.path.join(output_class, filename)
        )

        total_copied += 1

print("FINAL DATASET CREATED")
print("Images copied:", total_copied)

for class_name in sorted(os.listdir(OUTPUT)):
    folder = os.path.join(OUTPUT, class_name)

    if os.path.isdir(folder):
        count = len(os.listdir(folder))
        print(class_name, count)
