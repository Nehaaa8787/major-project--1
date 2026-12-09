import csv
import os
from PIL import Image
import matplotlib.pyplot as plt

FOLDER = "pmd_candidates_clean"
CSV_FILE = "pmd_near_duplicates.csv"

with open(CSV_FILE, newline="", encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

# Show the 40 closest pairs first
pairs.sort(key=lambda x: int(x["Hash Distance"]))
pairs = pairs[:40]

print("Displaying", len(pairs), "suspected duplicate pairs")

for index, pair in enumerate(pairs):

    path1 = os.path.join(FOLDER, pair["Image 1"])
    path2 = os.path.join(FOLDER, pair["Image 2"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, path in zip(axes, [path1, path2]):
        with Image.open(path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(os.path.basename(path))
        ax.axis("off")

    fig.suptitle(
        f"Pair {index + 1} | Hash distance: {pair['Hash Distance']}"
    )

    plt.tight_layout()
    plt.show()

    plt.close(fig)