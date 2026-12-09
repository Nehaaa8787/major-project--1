import os
import hashlib
import shutil

SOURCE = "dataset/cotton"
DESTINATION = "dataset_cleaned/cotton"

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Remove previous cleaned dataset to avoid retaining old classes
if os.path.exists(DESTINATION):
    shutil.rmtree(DESTINATION)

os.makedirs(DESTINATION, exist_ok=True)

total_original = 0
total_retained = 0
total_removed = 0

class_summary = {}


def get_hash(path):
    hasher = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


# Automatically process every class folder
for class_name in sorted(os.listdir(SOURCE)):

    source_class = os.path.join(SOURCE, class_name)

    if not os.path.isdir(source_class):
        continue

    destination_class = os.path.join(
        DESTINATION, class_name
    )

    os.makedirs(destination_class, exist_ok=True)

    seen_hashes = set()

    original_count = 0
    retained_count = 0

    for filename in sorted(os.listdir(source_class)):

        if not filename.lower().endswith(EXTENSIONS):
            continue

        source_path = os.path.join(
            source_class, filename
        )

        original_count += 1

        try:
            image_hash = get_hash(source_path)

            if image_hash in seen_hashes:
                continue

            seen_hashes.add(image_hash)

            destination_path = os.path.join(
                destination_class, filename
            )

            shutil.copy2(
                source_path,
                destination_path
            )

            retained_count += 1

        except Exception as error:
            print("Error:", source_path, error)

    removed_count = original_count - retained_count

    class_summary[class_name] = (
        original_count,
        retained_count,
        removed_count
    )

    total_original += original_count
    total_retained += retained_count
    total_removed += removed_count


print("\n===================================")
print("CLEAN DATASET CREATION SUMMARY")
print("===================================")

for class_name, counts in class_summary.items():

    original, retained, removed = counts

    print(f"\nClass: {class_name}")
    print("Original:", original)
    print("Retained:", retained)
    print("Duplicates excluded:", removed)

print("\n===================================")
print("FINAL SUMMARY")
print("===================================")

print("Total classes:", len(class_summary))
print("Original images:", total_original)
print("Retained images:", total_retained)
print("Duplicates excluded:", total_removed)

print("\nClean dataset saved at:", DESTINATION)
print("DATASET CLEANING COMPLETED!")