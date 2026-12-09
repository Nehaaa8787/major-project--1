import os
import csv
from PIL import Image, ImageFilter, ImageStat
from collections import Counter

# Dataset location
DATASET_PATH = "dataset/cotton"

# Report location
REPORT_PATH = "outputs/dataset_quality_report.csv"

# Supported image formats
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Quality thresholds (for review, not automatic deletion)
MIN_WIDTH = 224
MIN_HEIGHT = 224
DARK_THRESHOLD = 40
BRIGHT_THRESHOLD = 220
BLUR_THRESHOLD = 80

total_images = 0
total_corrupted = 0
total_low_resolution = 0
total_dark = 0
total_bright = 0
total_blurry = 0

all_dimensions = Counter()
class_counts = {}
inspection_results = []

print("=" * 60)
print("GATEPROTONET - EXTENDED DATASET INSPECTION")
print("=" * 60)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )


for class_name in sorted(os.listdir(DATASET_PATH)):

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.isdir(class_path):
        continue

    image_files = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    valid_count = 0
    corrupted_count = 0

    for image_file in sorted(image_files):

        image_path = os.path.join(class_path, image_file)

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:

                img = img.convert("RGB")

                width, height = img.size
                all_dimensions[img.size] += 1

                # Resolution check
                low_resolution = (
                    width < MIN_WIDTH or height < MIN_HEIGHT
                )

                # Brightness check
                grayscale = img.convert("L")
                brightness = ImageStat.Stat(grayscale).mean[0]

                dark = brightness < DARK_THRESHOLD
                bright = brightness > BRIGHT_THRESHOLD

                # Blur estimation using edge variation
                edges = grayscale.filter(ImageFilter.FIND_EDGES)
                sharpness = ImageStat.Stat(edges).var[0]

                blurry = sharpness < BLUR_THRESHOLD

                # Record quality concerns
                issues = []

                if low_resolution:
                    issues.append("Low resolution")

                if dark:
                    issues.append("Very dark")

                if bright:
                    issues.append("Overexposed")

                if blurry:
                    issues.append("Potentially blurry")

                inspection_results.append([
                    class_name,
                    image_file,
                    width,
                    height,
                    round(brightness, 2),
                    round(sharpness, 2),
                    ", ".join(issues) if issues else "No obvious issue"
                ])

                valid_count += 1

                total_low_resolution += int(low_resolution)
                total_dark += int(dark)
                total_bright += int(bright)
                total_blurry += int(blurry)

        except Exception as error:

            corrupted_count += 1

            inspection_results.append([
                class_name,
                image_file,
                "",
                "",
                "",
                "",
                "Corrupted or unreadable"
            ])

            print("Corrupted image:", image_path)

    class_counts[class_name] = valid_count

    total_images += valid_count
    total_corrupted += corrupted_count

    print(f"\nClass: {class_name}")
    print(f"Valid images: {valid_count}")
    print(f"Corrupted images: {corrupted_count}")


# Create output directory
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

# Save inspection report
with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Image Name",
        "Width",
        "Height",
        "Brightness",
        "Sharpness Estimate",
        "Quality Observation"
    ])

    writer.writerows(inspection_results)


# Final summary
print("\n" + "=" * 60)
print("DATASET QUALITY SUMMARY")
print("=" * 60)

print("Total valid images:", total_images)
print("Total corrupted images:", total_corrupted)
print("Number of classes:", len(class_counts))

print("\nImage count by class:")

for class_name, count in class_counts.items():
    print(f"{class_name}: {count}")

print("\nPotential quality issues:")
print("Low resolution images:", total_low_resolution)
print("Very dark images:", total_dark)
print("Overexposed images:", total_bright)
print("Potentially blurry images:", total_blurry)

print("\nMost common image dimensions:")

for dimension, count in all_dimensions.most_common(10):
    print(f"{dimension}: {count} images")

print("\nDetailed report saved at:", REPORT_PATH)

print("\nDATASET INSPECTION COMPLETED!")