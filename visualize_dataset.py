
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = "dataset/cotton"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

random.seed(42)

classes = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

fig, axes = plt.subplots(
    len(classes), 5,
    figsize=(17, 15),
    squeeze=False
)

for row, class_name in enumerate(classes):

    class_path = os.path.join(DATASET_PATH, class_name)

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]

    selected = random.sample(images, min(5, len(images)))

    for col in range(5):

        ax = axes[row, col]

        if col < len(selected):

            filename = selected[col]
            image_path = os.path.join(class_path, filename)

            with Image.open(image_path) as img:
                ax.imshow(img.convert("RGB"))

            ax.set_title(
                filename[:22],
                fontsize=8
            )

        ax.axis("off")

    # One clear label for each row
    axes[row, 0].set_ylabel(
        class_name.replace("_", " ").title(),
        fontsize=11,
        fontweight="bold",
        labelpad=15
    )

fig.suptitle(
    "Cotton Leaf Disease - Dataset Quality Inspection",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0.06, 0, 1, 0.96])

os.makedirs("outputs", exist_ok=True)

plt.savefig(
    "outputs/dataset_quality_inspection.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("Dataset quality visualization saved!")
