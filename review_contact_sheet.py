
import os
import csv
import math
from PIL import Image, ImageDraw

DATASET_PATH = "dataset/cotton"
CSV_PATH = "outputs/low_resolution_images.csv"
OUTPUT_DIR = "outputs/low_resolution_contact_sheets"

TARGET_CLASS = "Alternaria Leaf Spot"
IMAGES_PER_PAGE = 40

THUMB_WIDTH = 150
THUMB_HEIGHT = 120
CELL_WIDTH = 190
CELL_HEIGHT = 165

os.makedirs(OUTPUT_DIR, exist_ok=True)

selected_images = []

with open(CSV_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["Class"].lower() == TARGET_CLASS.lower():
            selected_images.append(row)

if not selected_images:
    raise ValueError("No flagged images found for this class.")

total_pages = math.ceil(len(selected_images) / IMAGES_PER_PAGE)

for page in range(total_pages):

    page_images = selected_images[
        page * IMAGES_PER_PAGE:
        (page + 1) * IMAGES_PER_PAGE
    ]

    columns = 4
    rows = math.ceil(len(page_images) / columns)

    sheet = Image.new(
        "RGB",
        (columns * CELL_WIDTH, rows * CELL_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, item in enumerate(page_images):

        image_path = os.path.join(
            DATASET_PATH,
            item["Class"],
            item["Image Name"]
        )

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                original_size = img.size
                img.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

                x = (index % columns) * CELL_WIDTH
                y = (index // columns) * CELL_HEIGHT

                image_x = x + (CELL_WIDTH - img.width) // 2

                sheet.paste(img, (image_x, y))

                draw.text(
                    (x + 5, y + 125),
                    item["Image Name"][:26],
                    fill="black"
                )

                draw.text(
                    (x + 5, y + 143),
                    f"{original_size[0]} x {original_size[1]}",
                    fill="blue"
                )

        except Exception as error:
            print("Could not load:", image_path, error)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{TARGET_CLASS}_page_{page + 1}.jpg"
    )

    sheet.save(output_path)

    print("Saved:", output_path)

print("\nTotal flagged images:", len(selected_images))
print("Total contact sheets:", total_pages)
print("CONTACT SHEET CREATION COMPLETED!")
