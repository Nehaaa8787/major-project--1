
import os
import csv
import math
from PIL import Image, ImageDraw, ImageFont

DATASET_DIR = "dataset/cotton/bacterial_blight"
CSV_PATH = "outputs/bacterial_duplicate_candidates.csv"
OUTPUT_DIR = "outputs/bacterial_pair_contact_sheets"

# Review the most similar candidates first
MAX_HASH_DISTANCE = 2
PAIRS_PER_PAGE = 6

os.makedirs(OUTPUT_DIR, exist_ok=True)

pairs = []

with open(CSV_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        distance = int(row["Hash Distance"])

        if distance <= MAX_HASH_DISTANCE:
            pairs.append((
                row["Image 1"],
                row["Image 2"],
                distance
            ))

print("Candidate pairs selected:", len(pairs))

font = ImageFont.load_default()

for page_start in range(0, len(pairs), PAIRS_PER_PAGE):
    page_pairs = pairs[page_start:page_start + PAIRS_PER_PAGE]

    pair_width = 600
    image_height = 190
    header_height = 35
    pair_height = image_height + header_height

    sheet = Image.new(
        "RGB",
        (pair_width, pair_height * len(page_pairs)),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, (name1, name2, distance) in enumerate(page_pairs):
        y = index * pair_height

        draw.text(
            (10, y + 5),
            f"Pair {page_start + index + 1} | Hash distance: {distance}",
            fill="black",
            font=font
        )

        for column, filename in enumerate([name1, name2]):
            path = os.path.join(DATASET_DIR, filename)

            x = column * 300

            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    img.thumbnail((280, 145))

                    sheet.paste(
                        img,
                        (x + 10, y + 35)
                    )

                draw.text(
                    (x + 10, y + 182),
                    filename[:42],
                    fill="black",
                    font=font
                )

            except Exception as error:
                draw.text(
                    (x + 10, y + 50),
                    f"Image error: {filename}",
                    fill="red",
                    font=font
                )

    page_number = page_start // PAIRS_PER_PAGE + 1

    output_path = os.path.join(
        OUTPUT_DIR,
        f"bacterial_pairs_page_{page_number}.jpg"
    )

    sheet.save(output_path, quality=95)
    print("Saved:", output_path)

print("\nVISUAL REVIEW SHEETS CREATED!")
print("Output folder:", OUTPUT_DIR)
