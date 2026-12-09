
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

from data_loader import get_loaders
from model import XceptionScreening


# =====================================================
# CONFIGURATION
# =====================================================

EPOCHS = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Separate checkpoint directory for revised project
SAVE_DIR = "outputs/checkpoints_7class"
os.makedirs(SAVE_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    SAVE_DIR, "screening_7class_best.pth"
)

FINAL_MODEL_PATH = os.path.join(
    SAVE_DIR, "screening_7class_final.pth"
)

HISTORY_PATH = "outputs/screening_history_7class.csv"


# =====================================================
# DATA LOADERS
# =====================================================

loaders = get_loaders("binary")

dataset = loaders["train"].dataset

healthy_idx = dataset.class_to_idx["healthy"]

# Original multiclass labels are converted into binary labels:
# Healthy = 0
# Diseased = 1

healthy_count = sum(
    1 for label in dataset.targets
    if label == healthy_idx
)

diseased_count = len(dataset.targets) - healthy_count

total = healthy_count + diseased_count

# Balanced class weights
weights = torch.tensor([
    total / (2 * healthy_count),
    total / (2 * diseased_count)
], dtype=torch.float32).to(DEVICE)


# =====================================================
# MODEL
# =====================================================

model = XceptionScreening().to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    patience=2,
    factor=0.5
)


# =====================================================
# TRAINING INFORMATION
# =====================================================

print("\n========== GATEPROTONET STAGE 1 ==========")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("\nBinary classification:")
print("0 = Healthy")
print("1 = Diseased")

print("\nDataset: Revised Seven-Class Dataset")

print("Training images:", len(loaders["train"].dataset))
print("Validation images:", len(loaders["val"].dataset))
print("Testing images:", len(loaders["test"].dataset))

print("\nHealthy training images:", healthy_count)
print("Diseased training images:", diseased_count)

print("\nClass weights:", weights.cpu().tolist())


# =====================================================
# TRAINING / VALIDATION FUNCTION
# =====================================================

def run_epoch(loader, training=True):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total_images = 0

    predictions_all = []
    labels_all = []

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            correct += (
                predictions == labels
            ).sum().item()

            total_images += batch_size

            predictions_all.extend(
                predictions.cpu().tolist()
            )

            labels_all.extend(
                labels.cpu().tolist()
            )

    avg_loss = total_loss / total_images

    accuracy = (
        100.0 * correct / total_images
    )

    macro_f1 = f1_score(
        labels_all,
        predictions_all,
        average="macro",
        zero_division=0
    )

    return (
        avg_loss,
        accuracy,
        macro_f1,
        labels_all,
        predictions_all
    )


# =====================================================
# MAIN TRAINING LOOP
# =====================================================

best_val_loss = float("inf")
history = []

print(
    "\nStarting Seven-Class Dataset Binary Screening Training...\n"
)

for epoch in range(EPOCHS):

    train_loss, train_acc, train_f1, _, _ = (
        run_epoch(
            loaders["train"],
            training=True
        )
    )

    val_loss, val_acc, val_f1, _, _ = (
        run_epoch(
            loaders["val"],
            training=False
        )
    )

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_acc:.2f}%")
    print(f"Train Macro F1: {train_f1:.4f}")

    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_acc:.2f}%")
    print(f"Val Macro F1: {val_f1:.4f}")

    print(f"Learning Rate: {current_lr:.7f}")

    history.append([
        epoch + 1,
        train_loss,
        train_acc,
        train_f1,
        val_loss,
        val_acc,
        val_f1,
        current_lr
    ])

    # Save best model using validation loss

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "class_mapping": {
                "healthy": 0,
                "diseased": 1
            },
            "class_weights": weights.cpu()
        }, BEST_MODEL_PATH)

        print("\nBest seven-class screening model saved!")


# =====================================================
# SAVE FINAL MODEL
# =====================================================

torch.save({
    "model_state_dict": model.state_dict(),
    "class_mapping": {
        "healthy": 0,
        "diseased": 1
    }
}, FINAL_MODEL_PATH)


# =====================================================
# SAVE TRAINING HISTORY
# =====================================================

os.makedirs("outputs", exist_ok=True)

with open(
    HISTORY_PATH,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "train_accuracy",
        "train_macro_f1",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "learning_rate"
    ])

    writer.writerows(history)


# =====================================================
# LOAD BEST MODEL
# =====================================================

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# =====================================================
# FINAL TEST EVALUATION
# =====================================================

test_loss, test_acc, test_f1, y_true, y_pred = (
    run_epoch(
        loaders["test"],
        training=False
    )
)

print("\n========== STAGE 1 FINAL TEST RESULTS ==========")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.2f}%")
print(f"Test Macro F1: {test_f1:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Healthy", "Diseased"],
        zero_division=0
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )
)


# =====================================================
# COMPLETION
# =====================================================

print("\n========================================")
print("STAGE 1 BINARY SCREENING COMPLETED!")
print("Dataset: Seven-Class Project")
print("Best model:", BEST_MODEL_PATH)
print("Final model:", FINAL_MODEL_PATH)
print("Training history:", HISTORY_PATH)
print("========================================")
