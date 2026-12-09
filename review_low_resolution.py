
import os
import csv

REPORT_PATH = "outputs/dataset_quality_report.csv"
OUTPUT_PATH = "outputs/low_resolution_images.csv"

MIN_WIDTH = 224
MIN_HEIGHT = 224

if not os.path.exists(REPORT_PATH):
    raise FileNotFoundError(
        "Dataset quality report not found. "
        "Run dataset_inspection.py first."
    )

low_resolution_images = []

with open(REPORT_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        try:
            width = int(row["Width"])
            height = int(row["Height"])

            if width < MIN_WIDTH or height < MIN_HEIGHT:
                low_resolution_images.append(row)

        except (ValueError, TypeError):
            continue

os.makedirs("outputs", exist_ok=True)

with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Class",
            "Image Name",
            "Width",
            "Height",
            "Brightness",
            "Sharpness Estimate",
            "Quality Observation"
        ]
    )

    writer.writeheader()
    writer.writerows(low_resolution_images)

print("=" * 50)
print("LOW-RESOLUTION IMAGE REVIEW")
print("=" * 50)

print("Total flagged images:", len(low_resolution_images))

print("\nClass-wise flagged images:")

class_counts = {}

for row in low_resolution_images:
    class_name = row["Class"]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name}: {count}")

print("\nDetailed list saved at:", OUTPUT_PATH)
