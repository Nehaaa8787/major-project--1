import os
import hashlib
from PIL import Image, ImageOps
from collections import defaultdict

FOLDERS = ["JPEGImages", "PMD"]
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

hashes = defaultdict(list)
valid = []
invalid = []

for folder in FOLDERS:
    print(f"\nScanning {folder}...")

    for filename in os.listdir(folder):
        if not filename.lower().endswith(EXTENSIONS):
            continue

        path = os.path.join(folder, filename)

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((256, 256))

                # Perceptual hash
                img = img.convert("L").resize((8, 8))
                pixels = list(img.getdata())
                avg = sum(pixels) / 64
                phash = "".join(
                    "1" if p >= avg else "0"
                    for p in pixels
                )

            valid.append(path)
            hashes[phash].append(path)

        except Exception:
            invalid.append(path)

print("\n========== QUICK REPORT ==========")
print("Valid images:", len(valid))
print("Invalid images:", len(invalid))

print("\nExact duplicates:")

exact = defaultdict(list)

for path in valid:
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    exact[digest].append(path)

for group in exact.values():
    if len(group) > 1:
        print(group)

print("\nPotential visual duplicates (review required):")

seen = set()
groups = []

items = list(hashes.items())

for i, (hash1, files1) in enumerate(items):
    for hash2, files2 in items[i + 1:]:
        distance = sum(a != b for a, b in zip(hash1, hash2))

        if distance <= 5:
            key = tuple(sorted(files1 + files2))
            if key not in seen:
                seen.add(key)
                groups.append((distance, files1, files2))

for distance, files1, files2 in groups:
    print(f"Distance {distance}: {files1} <-> {files2}")

print("\nPotential duplicate groups:", len(groups))
print("\nInvalid files:", invalid)
print("\nInspection completed. No images were modified.")