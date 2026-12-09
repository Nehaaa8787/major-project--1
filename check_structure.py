
import os

root = "dataset_final"

for current, dirs, files in os.walk(root):
    level = current.replace(root, "").count(os.sep)

    if level > 2:
        dirs[:] = []
        continue

    print("  " * level + os.path.basename(current) + "/")

    for filename in files[:3]:
        print("  " * (level + 1) + filename)

    if len(files) > 3:
        print("  " * (level + 1) + "...")