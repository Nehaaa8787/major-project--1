import os
import csv
from PIL import Image, ImageOps, ImageDraw
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

FOLDER = "pmd_candidates_clean"
CSV_FILE = "pmd_near_duplicates.csv"
OUTPUT = "PMD_Duplicate_Review.pdf"

with open(CSV_FILE, newline="", encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))

pairs.sort(key=lambda x: int(x["Hash Distance"]))

pairs = pairs[:40]

with PdfPages(OUTPUT) as pdf:

    for index, pair in enumerate(pairs):

        path1 = os.path.join(FOLDER, pair["Image 1"])
        path2 = os.path.join(FOLDER, pair["Image 2"])

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for ax, path in zip(axes, [path1, path2]):

            with Image.open(path) as img:
                ax.imshow(
                    ImageOps.exif_transpose(img).convert("RGB")
                )

            ax.set_title(os.path.basename(path))
            ax.axis("off")

        fig.suptitle(
            f"Pair {index + 1} | "
            f"Hash Distance: {pair['Hash Distance']}",
            fontsize=14
        )

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print("PDF created:", OUTPUT)
print("Total comparisons:", len(pairs))