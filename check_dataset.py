
import os
from collections import Counter
from PIL import Image

DATASET_DIR = "dataset_final/cotton"

EXPECTED_CLASSES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

print("\n========== EIGHT-CLASS DATASET CHECK ==========")

total_images = 0

for class_name in EXPECTED_CLASSES:

    class_path = os.path.join(DATASET_DIR, class_name)

    if not os.path.isdir(class_path):
        print(f"\nMISSING CLASS: {class_name}")
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    ]

    valid = 0
    invalid = []

    for filename in images:
        path = os.path.join(class_path, filename)

        try:
            with Image.open(path) as img:
                img.verify()
            valid += 1
        except Exception:
            invalid.append(filename)

    total_images += valid

    print(f"\n{class_name}")
    print("  Total images:", len(images))
    print("  Valid images:", valid)
    print("  Invalid images:", len(invalid))

    if invalid:
        print("  Invalid filenames:", invalid[:10])

print("\n==============================================")
print("TOTAL VALID IMAGES:", total_images)
print("==============================================")
