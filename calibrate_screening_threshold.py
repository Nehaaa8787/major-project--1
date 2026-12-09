import torch
import torch.nn.functional as F

import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

from model import XceptionScreening
from data_loader import get_loaders


# =====================================================
# CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SCREENING_PATH = (
    "outputs/checkpoints_7class/"
    "screening_7class_best.pth"
)

TARGET_DISEASED_RECALL = 0.98


# =====================================================
# LOAD VALIDATION DATA
# =====================================================

loaders = get_loaders("binary")

val_loader = loaders["val"]


print("\n========== SCREENING THRESHOLD CALIBRATION ==========")

print("Device:", DEVICE)

print(
    "Validation images:",
    len(val_loader.dataset)
)


# =====================================================
# LOAD TRAINED STAGE 1 MODEL
# =====================================================

model = XceptionScreening(
    num_classes=2
).to(DEVICE)


checkpoint = torch.load(
    SCREENING_PATH,
    map_location=DEVICE,
    weights_only=True
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# =====================================================
# COLLECT VALIDATION PREDICTIONS
# =====================================================

all_labels = []

all_probabilities = []


with torch.inference_mode():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        logits = model(images)

        probabilities = F.softmax(
            logits,
            dim=1
        )

        diseased_probabilities = (
            probabilities[:, 1]
        )

        all_probabilities.extend(
            diseased_probabilities.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


y_true = np.array(all_labels)

y_prob = np.array(all_probabilities)


# =====================================================
# EVALUATE THRESHOLDS
# =====================================================

print("\nEvaluating screening thresholds...\n")


thresholds = np.arange(
    0.01,
    0.501,
    0.01
)


results = []


for threshold in thresholds:

    y_pred = (
        y_prob >= threshold
    ).astype(int)


    accuracy = accuracy_score(
        y_true,
        y_pred
    )


    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )


    diseased_recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )


    healthy_recall = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )


    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    results.append({

        "threshold": threshold,

        "accuracy": accuracy,

        "precision": precision,

        "diseased_recall": diseased_recall,

        "healthy_recall": healthy_recall,

        "macro_f1": macro_f1

    })


    print(
        f"Threshold: {threshold:.2f} | "
        f"Accuracy: {accuracy * 100:.2f}% | "
        f"Diseased Recall: {diseased_recall * 100:.2f}% | "
        f"Healthy Recall: {healthy_recall * 100:.2f}% | "
        f"Macro F1: {macro_f1:.4f}"
    )


# =====================================================
# SELECT THRESHOLD
# =====================================================

eligible = [

    result for result in results

    if result["diseased_recall"]
    >= TARGET_DISEASED_RECALL

]


print("\n========== RECOMMENDED THRESHOLD ==========")


if eligible:

    # Highest threshold that still satisfies
    # the required diseased recall.
    best = max(
        eligible,
        key=lambda x: x["threshold"]
    )

    print(
        "\nThreshold satisfying target diseased recall:"
    )

else:

    # If target recall cannot be achieved,
    # choose the threshold with highest diseased recall.
    best = max(
        results,
        key=lambda x: (
            x["diseased_recall"],
            x["healthy_recall"]
        )
    )

    print(
        "\nTarget diseased recall could not be achieved."
    )


print(
    f"\nRecommended threshold: {best['threshold']:.2f}"
)

print(
    f"Validation accuracy: "
    f"{best['accuracy'] * 100:.2f}%"
)

print(
    f"Diseased recall: "
    f"{best['diseased_recall'] * 100:.2f}%"
)

print(
    f"Healthy recall: "
    f"{best['healthy_recall'] * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{best['macro_f1']:.4f}"
)


# =====================================================
# CONFUSION MATRIX
# =====================================================

best_predictions = (
    y_prob >= best["threshold"]
).astype(int)


print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_true,
        best_predictions,
        labels=[0, 1]
    )
)


# =====================================================
# SAVE RECOMMENDATION
# =====================================================

with open(
    "outputs/recommended_screening_threshold.txt",
    "w"
) as file:

    file.write(
        str(round(best["threshold"], 4))
    )


print(
    "\nRecommended threshold saved successfully!"
)

print(
    "File: outputs/recommended_screening_threshold.txt"
)

print("\nCalibration completed.")