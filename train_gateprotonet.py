import os
import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

from data_loader import get_loaders
from gateprotonet import GateProtoNet


# =====================================================
# 1. CONFIGURATION
# =====================================================

EPOCHS = 30

LEARNING_RATE = 0.0003

WEIGHT_DECAY = 0.0001

NUM_CLASSES = 7

PROTOTYPES_PER_CLASS = 3

MARGIN = 0.20

LAMBDA_CE = 1.0

LAMBDA_ATTRACTION = 0.1

LAMBDA_SEPARATION = 0.1


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Separate output directory for the updated experiment
SAVE_DIR = "outputs/checkpoints_7class_updated"

os.makedirs(SAVE_DIR, exist_ok=True)


BEST_MODEL_PATH = os.path.join(
    SAVE_DIR,
    "gateprotonet_7class_updated_best.pth"
)


FINAL_MODEL_PATH = os.path.join(
    SAVE_DIR,
    "gateprotonet_7class_updated_final.pth"
)


HISTORY_PATH = (
    "outputs/training_history_7class_updated.csv"
)


# =====================================================
# 2. DATA LOADERS
# =====================================================

loaders = get_loaders("multiclass")


class_names = loaders["train"].dataset.classes

class_to_idx = (
    loaders["train"].dataset.class_to_idx
)


assert len(class_names) == NUM_CLASSES, (
    f"Expected {NUM_CLASSES} classes, "
    f"but found {len(class_names)}"
)


# Ensure all splits have identical class mappings
for split in ["val", "test"]:

    assert (
        loaders[split].dataset.class_to_idx
        == class_to_idx
    ), f"Class mapping mismatch in {split} dataset!"


print("\n========== GATEPROTONET STAGE 2 ==========")

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


print("\nDataset: Updated Seven-Class Dataset")

print("Number of classes:", NUM_CLASSES)

print(
    "Prototypes per class:",
    PROTOTYPES_PER_CLASS
)

print(
    "Total prototypes:",
    NUM_CLASSES * PROTOTYPES_PER_CLASS
)


print("\nClass mapping:")

for name, index in class_to_idx.items():

    print(f"{index}: {name}")


for split in ["train", "val", "test"]:

    print(
        f"{split.upper()} images:",
        len(loaders[split].dataset)
    )


# =====================================================
# 3. MODEL INITIALIZATION
# =====================================================

model = GateProtoNet(
    num_classes=NUM_CLASSES,
    prototypes_per_class=PROTOTYPES_PER_CLASS
).to(DEVICE)


total_parameters = sum(
    p.numel()
    for p in model.parameters()
)


print(
    "\nModel parameters:",
    total_parameters
)


# =====================================================
# 4. OPTIMIZER AND SCHEDULER
# =====================================================

criterion = nn.CrossEntropyLoss()


optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)


# =====================================================
# 5. PROTOTYPE LOSS FUNCTIONS
# =====================================================

def prototype_losses(similarities, labels):

    # similarities shape:
    # [batch_size, num_classes, prototypes_per_class]

    batch_size = labels.size(0)


    # Maximum similarity for every class
    class_similarity = similarities.max(
        dim=2
    ).values


    # Similarity corresponding to the correct class
    correct_similarity = class_similarity[
        torch.arange(
            batch_size,
            device=DEVICE
        ),
        labels
    ]


    # Attraction loss:
    # Encourage features to be close to correct prototypes
    attraction_loss = (
        1.0 - correct_similarity
    ).mean()


    # Identify incorrect classes
    incorrect_mask = F.one_hot(
        labels,
        num_classes=NUM_CLASSES
    ).bool()


    incorrect_similarity = (
        class_similarity.masked_fill(
            incorrect_mask,
            -1.0
        )
    )


    # Highest similarity among incorrect classes
    max_incorrect_similarity = (
        incorrect_similarity.max(dim=1).values
    )


    # Separation loss:
    # Maintain a margin between correct and incorrect classes
    separation_loss = F.relu(
        max_incorrect_similarity
        - correct_similarity
        + MARGIN
    ).mean()


    return attraction_loss, separation_loss


# =====================================================
# 6. TRAINING / VALIDATION FUNCTION
# =====================================================

def run_epoch(loader, training=True):

    if training:

        model.train()

    else:

        model.eval()


    total_loss = 0.0

    total_correct = 0

    total_samples = 0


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

                optimizer.zero_grad(
                    set_to_none=True
                )


            # Forward pass
            logits, similarities = model(images)


            # Classification loss
            classification_loss = criterion(
                logits,
                labels
            )


            # Prototype losses
            attraction_loss, separation_loss = (
                prototype_losses(
                    similarities,
                    labels
                )
            )


            # Combined objective
            loss = (
                LAMBDA_CE * classification_loss
                + LAMBDA_ATTRACTION * attraction_loss
                + LAMBDA_SEPARATION * separation_loss
            )


            # Backpropagation
            if training:

                loss.backward()


                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )


                optimizer.step()


            batch_size = labels.size(0)


            total_loss += (
                loss.item() * batch_size
            )


            predictions = logits.argmax(dim=1)


            total_correct += (
                predictions == labels
            ).sum().item()


            total_samples += batch_size


            predictions_all.extend(
                predictions.detach().cpu().tolist()
            )


            labels_all.extend(
                labels.detach().cpu().tolist()
            )


    avg_loss = (
        total_loss / total_samples
    )


    accuracy = (
        100.0 * total_correct / total_samples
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
# 7. TRAINING LOOP
# =====================================================

best_f1 = -1.0

history = []


print(
    "\nStarting Seven-Class Stage 2 Training...\n"
)


for epoch in range(EPOCHS):


    # -----------------------------
    # Training
    # -----------------------------

    (
        train_loss,
        train_acc,
        train_f1,
        _,
        _
    ) = run_epoch(
        loaders["train"],
        training=True
    )


    # -----------------------------
    # Validation
    # -----------------------------

    (
        val_loss,
        val_acc,
        val_f1,
        _,
        _
    ) = run_epoch(
        loaders["val"],
        training=False
    )


    scheduler.step()


    current_lr = optimizer.param_groups[0]["lr"]


    # -----------------------------
    # Epoch Results
    # -----------------------------

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}]"
    )


    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: {train_acc:.2f}%"
    )

    print(
        f"Train Macro F1: {train_f1:.4f}"
    )


    print(
        f"Val Loss: {val_loss:.4f}"
    )

    print(
        f"Val Accuracy: {val_acc:.2f}%"
    )

    print(
        f"Val Macro F1: {val_f1:.4f}"
    )


    print(
        f"Learning Rate: {current_lr:.7f}"
    )


    # Save epoch history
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


    # -----------------------------
    # Save Best Model
    # -----------------------------

    if val_f1 > best_f1:

        best_f1 = val_f1


        torch.save({

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "val_loss": val_loss,

            "val_accuracy": val_acc,

            "val_macro_f1": val_f1,

            "class_names": class_names,

            "class_to_idx": class_to_idx,

            "num_classes": NUM_CLASSES,

            "prototypes_per_class": PROTOTYPES_PER_CLASS

        }, BEST_MODEL_PATH)


        print(
            "\nBest seven-class GateProtoNet model saved!"
        )


# =====================================================
# 8. SAVE FINAL MODEL
# =====================================================

torch.save({

    "model_state_dict": model.state_dict(),

    "class_names": class_names,

    "class_to_idx": class_to_idx,

    "num_classes": NUM_CLASSES,

    "prototypes_per_class": PROTOTYPES_PER_CLASS

}, FINAL_MODEL_PATH)


# =====================================================
# 9. SAVE TRAINING HISTORY
# =====================================================

os.makedirs(
    "outputs",
    exist_ok=True
)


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
# 10. LOAD BEST MODEL
# =====================================================

checkpoint = torch.load(
    BEST_MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


print(
    "\nLoaded best model from epoch:",
    checkpoint["epoch"]
)


# =====================================================
# 11. FINAL TEST EVALUATION
# =====================================================

(
    test_loss,
    test_acc,
    test_f1,
    y_true,
    y_pred
) = run_epoch(
    loaders["test"],
    training=False
)


print(
    "\n========== FINAL SEVEN-CLASS TEST RESULTS =========="
)


print(
    f"Test Loss: {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_acc:.2f}%"
)

print(
    f"Test Macro F1: {test_f1:.4f}"
)


# =====================================================
# 12. CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report:\n")


print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    )
)


# =====================================================
# 13. CONFUSION MATRIX
# =====================================================

print("\nConfusion Matrix:\n")


print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )
)


# =====================================================
# 14. COMPLETION
# =====================================================

print("\n========================================")

print(
    "SEVEN-CLASS GATEPROTONET TRAINING COMPLETED!"
)

print(
    "Best model:",
    BEST_MODEL_PATH
)

print(
    "Final model:",
    FINAL_MODEL_PATH
)

print(
    "Training history:",
    HISTORY_PATH
)

print("========================================")