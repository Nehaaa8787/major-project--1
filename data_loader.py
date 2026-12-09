
import os
import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter


# =====================================================
# CONFIGURATION
# =====================================================

DATA_DIR = "dataset_7class_updated_split"

IMAGE_SIZE = 224
BATCH_SIZE = 16

NUM_WORKERS = 0

EXPECTED_CLASSES = 7

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# DATA LOADER FUNCTION
# =====================================================

def get_loaders(task="multiclass"):

    if task not in ["multiclass", "binary"]:
        raise ValueError(
            "Task must be 'multiclass' or 'binary'"
        )

    # -------------------------------------------------
    # TRAINING TRANSFORMATIONS
    # -------------------------------------------------

    train_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(),

        transforms.RandomRotation(20),

        transforms.ColorJitter(
            brightness=0.20,
            contrast=0.20,
            saturation=0.15
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # -------------------------------------------------
    # VALIDATION AND TEST TRANSFORMATIONS
    # -------------------------------------------------

    eval_transform = transforms.Compose([

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    loaders = {}

    expected_mapping = None

    # -------------------------------------------------
    # LOAD TRAIN, VALIDATION AND TEST DATA
    # -------------------------------------------------

    for split in ["train", "val", "test"]:

        folder = os.path.join(DATA_DIR, split)

        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Dataset split not found: {folder}"
            )

        transform = (
            train_transform
            if split == "train"
            else eval_transform
        )

        dataset = datasets.ImageFolder(
            folder,
            transform=transform
        )

        if split == "train":

            if len(dataset.classes) != EXPECTED_CLASSES:
                raise ValueError(
                    f"Expected {EXPECTED_CLASSES} classes, "
                    f"found {len(dataset.classes)}"
                )

            expected_mapping = dataset.class_to_idx.copy()

        elif dataset.class_to_idx != expected_mapping:

            raise ValueError(
                f"Class mapping mismatch in {split}"
            )

        # -------------------------------------------------
        # BINARY LABEL CONVERSION
        # Healthy = 0
        # Diseased = 1
        # -------------------------------------------------

        if task == "binary":

            if "healthy" not in dataset.class_to_idx:
                raise ValueError(
                    "Healthy class not found"
                )

            healthy_index = dataset.class_to_idx["healthy"]

            dataset.target_transform = (
                lambda label, h=healthy_index:
                0 if label == h else 1
            )

        # -------------------------------------------------
        # WEIGHTED SAMPLING FOR MULTICLASS TRAINING
        # -------------------------------------------------

        if split == "train" and task == "multiclass":

            class_counts = Counter(dataset.targets)

            class_weights = {
                class_id: 1.0 / count
                for class_id, count in class_counts.items()
            }

            sample_weights = [
                class_weights[label]
                for label in dataset.targets
            ]

            sampler = WeightedRandomSampler(
                sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )

            loaders[split] = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                sampler=sampler,
                num_workers=NUM_WORKERS,
                pin_memory=torch.cuda.is_available()
            )

        else:

            loaders[split] = DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=(split == "train"),
                num_workers=NUM_WORKERS,
                pin_memory=torch.cuda.is_available()
            )

        print(
            f"{split.upper()}: {len(dataset)} images"
        )

    # -------------------------------------------------
    # DISPLAY CLASS MAPPING
    # -------------------------------------------------

    print("\nClass mapping:")

    print(loaders["train"].dataset.class_to_idx)

    print("\nTask:", task)

    print("Device:", DEVICE)

    return loaders


# =====================================================
# TEST DATA LOADER
# =====================================================

if __name__ == "__main__":

    print("\n========== SEVEN-CLASS MULTICLASS DATASET ==========")

    loaders = get_loaders("multiclass")

    images, labels = next(iter(loaders["train"]))

    print("\nMulticlass batch:")
    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Labels present:", labels.unique())

    print("\n========== BINARY SCREENING DATASET ==========")

    binary_loaders = get_loaders("binary")

    images, labels = next(iter(binary_loaders["train"]))

    print("\nBinary batch:")
    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Labels present:", labels.unique())

    print("\n========== DATA LOADING COMPLETED ==========")
