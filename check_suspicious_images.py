
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = "dataset/cotton"
OUTPUT_PATH = "outputs"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Automatically locate Fusarium folder
folders = [
    f for f in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, f))
]

fusarium_folder = next(
    (
        f for f in folders
        if "wilt" in f.lower()
    ),
    None
)

if fusarium_folder is None:
    print("Fusarium folder not found.")
    print("Available folders:", folders)
    raise SystemExit

folder = os.path.join(DATASET_PATH, fusarium_folder)

print("Using folder:", folder)

files = [
    f for f in os.listdir(folder)
    if f.lower().endswith(IMAGE_EXTENSIONS)
]

if not files:
    print("No images found!")
    raise SystemExit

random.seed(21)
selected = random.sample(files, min(20, len(files)))

fig, axes = plt.subplots(4, 5, figsize=(16, 12))

for ax, filename in zip(axes.flat, selected):

    path = os.path.join(folder, filename)

    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(filename[:20], fontsize=8)
    ax.axis("off")

for ax in axes.flat[len(selected):]:
    ax.axis("off")

plt.suptitle(
    "Fusarium Wilt - Detailed Image Inspection",
    fontsize=15
)

plt.tight_layout()

os.makedirs(OUTPUT_PATH, exist_ok=True)

plt.savefig(
    os.path.join(OUTPUT_PATH, "fusarium_quality_check.png"),
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nFusarium inspection completed!")
print("Images inspected:", len(selected))
