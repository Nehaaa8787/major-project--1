
import copy
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    WeightedRandomSampler
)

from torchvision import datasets, transforms

from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset_7class_updated_split"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

VERIFIED_DIR = BASE_DIR / "feedback_data" / "verified"

ORIGINAL_CHECKPOINT = (
    BASE_DIR
    / "outputs"
    / "checkpoints_7class_updated"
    / "gateprotonet_7class_updated_best.pth"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "incremental_checkpoints"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NEW_CHECKPOINT = (
    OUTPUT_DIR / "gateprotonet_incremental_v1.pth"
)

HISTORY_FILE = OUTPUT_DIR / "incremental_history.csv"

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

NUM_CLASSES = 7

BATCH_SIZE = 16

EPOCHS = 3

LEARNING_RATE = 0.00003

WEIGHT_DECAY = 0.0001

RANDOM_SEED = 42

# Number of times verified samples are included
# in the combined training dataset.
FEEDBACK_REPETITIONS = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 3. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


eval_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 4. VERIFIED FEEDBACK DATASET
# ============================================================

class VerifiedFeedbackDataset(Dataset):

    def __init__(self, root, transform=None):

        self.root = Path(root)

        self.transform = transform

        self.classes = CLASS_NAMES

        self.class_to_idx = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

        self.samples = []

        for class_name in CLASS_NAMES:

            class_dir = self.root / class_name

            # Empty class folders are allowed.
            if not class_dir.exists():
                continue

            class_index = self.class_to_idx[class_name]

            for image_path in sorted(class_dir.rglob("*")):

                if (
                    image_path.is_file()
                    and image_path.suffix.lower()
                    in VALID_EXTENSIONS
                ):

                    self.samples.append(
                        (image_path, class_index)
                    )

        self.targets = [
            label for _, label in self.samples
        ]

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image, label


# ============================================================
# 5. DIRECTORY VALIDATION
# ============================================================

def validate_directories():

    print("\nChecking project directories...")

    required_directories = [
        TRAIN_DIR,
        VAL_DIR,
        VERIFIED_DIR
    ]

    for directory in required_directories:

        if not directory.exists():

            raise FileNotFoundError(
                f"Directory not found: {directory}"
            )

    if not ORIGINAL_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Original checkpoint not found:\n"
            f"{ORIGINAL_CHECKPOINT}"
        )

    print("All required directories found.")

    print("Original checkpoint found.")


# ============================================================
# 6. LOAD DATASETS
# ============================================================

def load_datasets():

    print("\nLoading original training dataset...")

    original_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    print("Loading validation dataset...")

    validation_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=eval_transform
    )

    print("Loading verified feedback dataset...")

    verified_dataset = VerifiedFeedbackDataset(
        VERIFIED_DIR,
        transform=train_transform
    )

    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    # Check original training class mapping.
    if original_dataset.class_to_idx != expected_mapping:

        raise ValueError(
            "Original training class mapping mismatch.\n"
            f"Found: {original_dataset.class_to_idx}\n"
            f"Expected: {expected_mapping}"
        )

    # Check validation class mapping.
    if validation_dataset.class_to_idx != expected_mapping:

        raise ValueError(
            "Validation class mapping mismatch.\n"
            f"Found: {validation_dataset.class_to_idx}\n"
            f"Expected: {expected_mapping}"
        )

    # Verified dataset allows empty classes.
    if verified_dataset.class_to_idx != expected_mapping:

        raise ValueError(
            "Verified feedback class mapping mismatch."
        )

    if len(verified_dataset) == 0:

        raise ValueError(
            "No verified feedback images found.\n"
            "Approve feedback before incremental training."
        )

    print("\nDATASET SUMMARY")

    print(
        "Original training images:",
        len(original_dataset)
    )

    print(
        "Verified feedback images:",
        len(verified_dataset)
    )

    print(
        "Validation images:",
        len(validation_dataset)
    )

    print("\nVerified class distribution:")

    for class_index, class_name in enumerate(CLASS_NAMES):

        count = sum(
            1 for target in verified_dataset.targets
            if target == class_index
        )

        print(f"{class_name}: {count}")

    return (
        original_dataset,
        verified_dataset,
        validation_dataset
    )


# ============================================================
# 7. CREATE INCREMENTAL TRAINING LOADER
# ============================================================

def create_incremental_loader(
    original_dataset,
    verified_dataset
):

    print("\nCombining original data and verified feedback...")

    # Original training data is retained as replay data.
    # Verified samples receive additional representation.

    dataset_parts = [original_dataset]

    for _ in range(FEEDBACK_REPETITIONS):

        dataset_parts.append(verified_dataset)

    combined_dataset = ConcatDataset(dataset_parts)

    combined_targets = (
        list(original_dataset.targets)
        +
        verified_dataset.targets * FEEDBACK_REPETITIONS
    )

    class_counts = [
        sum(
            1 for target in combined_targets
            if target == class_index
        )
        for class_index in range(NUM_CLASSES)
    ]

    class_weights = [
        1.0 / max(count, 1)
        for count in class_counts
    ]

    sample_weights = [
        class_weights[target]
        for target in combined_targets
    ]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(combined_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(
        "Combined training samples:",
        len(combined_dataset)
    )

    print(
        "Feedback repetitions:",
        FEEDBACK_REPETITIONS
    )

    return train_loader


# ============================================================
# 8. VALIDATION LOADER
# ============================================================

def create_validation_loader(validation_dataset):

    return DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


# ============================================================
# 9. LOAD GATEPROTONET
# ============================================================

def load_model():

    from gateprotonet import GateProtoNet

    print("\nLoading GateProtoNet...")

    try:

        model = GateProtoNet(
            num_classes=NUM_CLASSES,
            prototypes_per_class=3
        )

    except TypeError:

        model = GateProtoNet()

    checkpoint = torch.load(
        ORIGINAL_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # Handle DataParallel checkpoints.
    if any(
        key.startswith("module.")
        for key in state_dict.keys()
    ):

        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(DEVICE)

    print("Original trained checkpoint loaded successfully.")

    return model


# ============================================================
# 10. EXTRACT LOGITS
# ============================================================

def get_logits(output):

    if isinstance(output, dict):

        if "logits" in output:

            return output["logits"]

        raise ValueError(
            "Model output dictionary has no logits."
        )

    if isinstance(output, (tuple, list)):

        return output[0]

    return output


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    all_predictions = []

    all_targets = []

    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            output = model(images)

            logits = get_logits(output)

            loss = criterion(
                logits,
                labels
            )

            total_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_targets.extend(
                labels.cpu().tolist()
            )

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    average_loss = total_loss / max(len(loader), 1)

    return average_loss, accuracy, macro_f1


# ============================================================
# 12. INCREMENTAL TRAINING
# ============================================================

def train_incrementally(
    model,
    train_loader,
    validation_loader
):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_f1 = -1.0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    history = []

    print("\nStarting incremental training...")

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            output = model(images)

            logits = get_logits(output)

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = (
            running_loss / max(len(train_loader), 1)
        )

        train_accuracy = correct / max(total, 1)

        val_loss, val_accuracy, val_f1 = evaluate_model(
            model,
            validation_loader
        )

        print("\n" + "=" * 55)

        print(f"Epoch: {epoch + 1}/{EPOCHS}")

        print(f"Training Loss: {train_loss:.4f}")

        print(
            f"Training Accuracy: "
            f"{train_accuracy * 100:.2f}%"
        )

        print(f"Validation Loss: {val_loss:.4f}")

        print(
            f"Validation Accuracy: "
            f"{val_accuracy * 100:.2f}%"
        )

        print(f"Validation Macro F1: {val_f1:.4f}")

        history.append({

            "epoch": epoch + 1,

            "train_loss": train_loss,

            "train_accuracy": train_accuracy,

            "val_loss": val_loss,

            "val_accuracy": val_accuracy,

            "val_macro_f1": val_f1

        })

        if val_f1 > best_f1:

            best_f1 = val_f1

            best_state = copy.deepcopy(
                model.state_dict()
            )

            print("Best validation checkpoint updated.")

    model.load_state_dict(best_state)

    return model, best_f1, history


# ============================================================
# 13. SAVE INCREMENTAL MODEL
# ============================================================

def save_incremental_model(
    model,
    best_f1,
    history
):

    checkpoint_data = {

        "model_state_dict": model.state_dict(),

        "num_classes": NUM_CLASSES,

        "class_names": CLASS_NAMES,

        "model_version": "incremental_v1",

        "best_validation_macro_f1": best_f1,

        "epochs": EPOCHS,

        "learning_rate": LEARNING_RATE

    }

    torch.save(
        checkpoint_data,
        NEW_CHECKPOINT
    )

    with open(
        HISTORY_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "val_macro_f1"
            ]
        )

        writer.writeheader()

        writer.writerows(history)

    print("\nIncremental model saved successfully.")

    print("Checkpoint:", NEW_CHECKPOINT)

    print("Training history:", HISTORY_FILE)


# ============================================================
# 14. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("       COTTON DISEASE INCREMENTAL LEARNING")

    print("=" * 65)

    print("Device:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    validate_directories()

    (
        original_dataset,
        verified_dataset,
        validation_dataset
    ) = load_datasets()

    train_loader = create_incremental_loader(
        original_dataset,
        verified_dataset
    )

    validation_loader = create_validation_loader(
        validation_dataset
    )

    model = load_model()

    # --------------------------------------------------------
    # ORIGINAL MODEL EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating original model...")

    original_loss, original_accuracy, original_f1 = (
        evaluate_model(
            model,
            validation_loader
        )
    )

    print("\nORIGINAL MODEL PERFORMANCE")

    print(f"Validation Loss: {original_loss:.4f}")

    print(
        f"Validation Accuracy: "
        f"{original_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Macro F1: {original_f1:.4f}"
    )

    # --------------------------------------------------------
    # INCREMENTAL TRAINING
    # --------------------------------------------------------

    model, best_f1, history = train_incrementally(
        model,
        train_loader,
        validation_loader
    )

    # --------------------------------------------------------
    # SAVE NEW MODEL
    # --------------------------------------------------------

    save_incremental_model(
        model,
        best_f1,
        history
    )

    # --------------------------------------------------------
    # FINAL EVALUATION
    # --------------------------------------------------------

    print("\nFINAL INCREMENTAL MODEL EVALUATION")

    new_loss, new_accuracy, new_f1 = evaluate_model(
        model,
        validation_loader
    )

    print(f"Validation Loss: {new_loss:.4f}")

    print(
        f"Validation Accuracy: "
        f"{new_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Macro F1: {new_f1:.4f}"
    )

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    print("\n" + "=" * 55)

    print("       ORIGINAL VS INCREMENTAL MODEL")

    print("=" * 55)

    print(
        f"Original Accuracy: "
        f"{original_accuracy * 100:.2f}%"
    )

    print(
        f"Incremental Accuracy: "
        f"{new_accuracy * 100:.2f}%"
    )

    print(
        f"Original Macro F1: {original_f1:.4f}"
    )

    print(
        f"Incremental Macro F1: {new_f1:.4f}"
    )

    if new_f1 >= original_f1:

        print(
            "\nValidation Macro F1 maintained or improved."
        )

    else:

        print(
            "\nWARNING: Incremental model validation "
            "Macro F1 decreased."
        )

        print(
            "Do not replace the original model yet."
        )

    print("\nOriginal checkpoint remains unchanged.")

    print("\nIncremental learning completed.")

    print("=" * 65)


if __name__ == "__main__":

    main()
