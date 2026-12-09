
import os
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

CSV_PATH = "outputs/exact_duplicates.csv"
OUTPUT_DIR = "outputs/exact_duplicate_review"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

groups = list(df.groupby("Group_ID"))
PAGE_SIZE = 9

CARD_W = 440
CARD_H = 250
COLS = 3
ROWS = 3

font = ImageFont.load_default()

for page_start in range(0, len(groups), PAGE_SIZE):

    subset = groups[page_start:page_start + PAGE_SIZE]

    page = Image.new(
        "RGB",
        (COLS * CARD_W, ROWS * CARD_H),
        "white"
    )

    draw = ImageDraw.Draw(page)

    for index, (group_id, group) in enumerate(subset):

        col = index % COLS
        row_num = index // COLS

        x = col * CARD_W
        y = row_num * CARD_H

        draw.text(
            (x + 8, y + 5),
            f"Duplicate Group {group_id}",
            fill="red",
            font=font
        )

        for j, (_, item) in enumerate(group.head(2).iterrows()):

            path = item["File_Path"]
            image_x = x + 8 + j * 215
            image_y = y + 30

            try:
                with Image.open(path) as source:
                    img = source.convert("RGB")
                    img.thumbnail((205, 165))

                page.paste(img, (image_x, image_y))

                label = f'{item["Class"]}: {item["Filename"]}'

                draw.text(
                    (image_x, y + 200),
                    label[:38],
                    fill="black",
                    font=font
                )

            except Exception as error:
                print("Could not load:", path, error)

    page_number = page_start // PAGE_SIZE + 1

    output = os.path.join(
        OUTPUT_DIR,
        f"exact_duplicates_page_{page_number}.jpg"
    )

    page.save(output, quality=95)
    print("Saved:", output)

print("\nEXACT DUPLICATE REVIEW SHEETS CREATED!")
print("Total duplicate groups:", len(groups))
print("Output folder:", OUTPUT_DIR)
