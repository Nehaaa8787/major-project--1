
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

CSV_PATH = "outputs/cleaned_cross_class_candidates.csv"
OUTPUT_DIR = "outputs"

df = pd.read_csv(CSV_PATH)

# Select strongest similarity candidates
selected = df[df["distance"] <= 2].copy()

selected = selected.head(30)

if len(selected) == 0:
    print("No cross-class candidates with distance <= 2.")
    raise SystemExit

fig, axes = plt.subplots(
    len(selected), 2,
    figsize=(12, max(4, len(selected) * 2.5))
)

if len(selected) == 1:
    axes = [axes]

for i, (_, row) in enumerate(selected.iterrows()):

    for j, column in enumerate(["image_1", "image_2"]):

        path = row[column]

        try:
            with Image.open(path) as img:
                axes[i][j].imshow(img.convert("RGB"))

            axes[i][j].set_title(
                f"{row['class_1'] if j == 0 else row['class_2']}\n"
                f"{os.path.basename(path)}",
                fontsize=9
            )

        except Exception as error:
            axes[i][j].text(
                0.5, 0.5, f"Cannot load image\n{error}",
                ha="center", va="center"
            )

        axes[i][j].axis("off")

    fig.text(
        0.5,
        1 - (i + 0.5) / len(selected),
        f"Pair {i+1} | Distance: {row['distance']}",
        ha="center",
        fontsize=9
    )

plt.suptitle(
    "Cross-Class Similarity Inspection",
    fontsize=16
)

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "cross_class_similarity_review.png"
)

plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.show()

print("Visual inspection image saved:", output_path)
print("Pairs displayed:", len(selected))
