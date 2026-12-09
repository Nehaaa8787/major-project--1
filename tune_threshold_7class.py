import os
import csv
import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    recall_score
)

from data_loader import get_loaders
from model import XceptionScreening
from gateprotonet import GateProtoNet


# =====================================================
# CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SCREENING_CHECKPOINT = (
    "outputs/checkpoints_7class/screening_7class_best.pth"
)

CLASSIFICATION_CHECKPOINT = (
    "outputs/checkpoints_7class/gateprotonet_7class_best.pth"
)

OUTPUT_DIR = "outputs/threshold_analysis_7class"

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLDS = [
    0.20, 0.25, 0.30, 0.35,
    0.40, 0.45, 0.50
]


# =====================================================
# LOAD VALIDATION DATA
# =====================================================

print("\n========== THRESHOLD TUNING ==========")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("\nLoading validation datasets...")

binary_loaders = get_loaders("binary")
multiclass_loaders = get_loaders("multiclass")

screening_loader = binary_loaders["val"]
classification_loader = multiclass_loaders["val"]

class_names = (
    classification_loader.dataset.classes
)

class_to_idx = (
    classification_loader.dataset.class_to_idx
)

NUM_CLASSES = len(class_names)

HEALTHY_INDEX = class_to_idx["healthy"]

assert NUM_CLASSES == 7, (
    f"Expected 7 classes, found {NUM_CLASSES}"
)

assert (
    screening_loader.dataset.samples
    == classification_loader.dataset.samples
), "Validation image ordering mismatch!"

print("\nClass mapping:")

for name, index in class_to_idx.items():
    print(f"{index}: {name}")

print(
    "\nValidation images:",
    len(classification_loader.dataset)
)


# =====================================================
# LOAD STAGE 1 MODEL
# =====================================================

print("\nLoading Stage 1 screening model...")

screening_checkpoint = torch.load(
    SCREENING_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model_stage1 = XceptionScreening().to(DEVICE)

model_stage1.load_state_dict(
    screening_checkpoint["model_state_dict"]
)

model_stage1.eval()

print("Stage 1 checkpoint loaded successfully.")


# =====================================================
# LOAD STAGE 2 MODEL
# =====================================================

print("\nLoading Stage 2 GateProtoNet model...")

classification_checkpoint = torch.load(
    CLASSIFICATION_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

assert classification_checkpoint["num_classes"] == 7

assert (
    classification_checkpoint["class_to_idx"]
    == class_to_idx
), "Stage 2 checkpoint class mapping mismatch!"

model_stage2 = GateProtoNet(
    num_classes=NUM_CLASSES,
    prototypes_per_class=3
).to(DEVICE)

model_stage2.load_state_dict(
    classification_checkpoint["model_state_dict"]
)

model_stage2.eval()

print("Stage 2 checkpoint loaded successfully.")


# =====================================================
# GENERATE VALIDATION PREDICTIONS
# =====================================================

print("\nGenerating validation predictions...")

screening_probabilities = []
stage2_predictions = []
true_labels = []

with torch.inference_mode():

    for (
        (screen_images, binary_labels),
        (class_images, multiclass_labels)
    ) in zip(
        screening_loader,
        classification_loader
    ):

        # Confirm both loaders contain the same images.
        assert torch.equal(
            screen_images,
            class_images
        ), "Image mismatch between validation loaders!"

        screen_images = screen_images.to(DEVICE)

        class_images = class_images.to(DEVICE)

        # -----------------------------
        # STAGE 1
        # -----------------------------

        screening_logits = model_stage1(
            screen_images
        )

        diseased_probabilities = torch.softmax(
            screening_logits,
            dim=1
        )[:, 1]

        screening_probabilities.extend(
            diseased_probabilities.cpu().tolist()
        )

        # -----------------------------
        # STAGE 2
        # -----------------------------

        classification_logits, similarities = (
            model_stage2(class_images)
        )

        predictions = classification_logits.argmax(
            dim=1
        )

        stage2_predictions.extend(
            predictions.cpu().tolist()
        )

        true_labels.extend(
            multiclass_labels.tolist()
        )


screening_probabilities = np.array(
    screening_probabilities
)

stage2_predictions = np.array(
    stage2_predictions
)

true_labels = np.array(true_labels)

print(
    "\nValidation predictions generated:",
    len(true_labels)
)


# =====================================================
# VERIFY BINARY SCREENING LABELS
# =====================================================

expected_binary_labels = np.array([
    0 if label == HEALTHY_INDEX else 1
    for label in true_labels
])

actual_binary_labels = np.array([
    0 if probability < 0 else 1
    for probability in screening_probabilities
])

assert len(screening_probabilities) == len(true_labels)


# =====================================================
# THRESHOLD EVALUATION
# =====================================================

results = []

detailed_reports = {}

print("\n========== THRESHOLD COMPARISON ==========")

for threshold in THRESHOLDS:

    # Stage 1 routing:
    # Below threshold = Healthy
    # At or above threshold = Diseased

    routed_to_stage2 = (
        screening_probabilities >= threshold
    )

    # Final predictions:
    # Healthy predictions remain healthy.
    # Diseased predictions are classified by Stage 2.

    final_predictions = np.full(
        len(true_labels),
        HEALTHY_INDEX,
        dtype=int
    )

    final_predictions[routed_to_stage2] = (
        stage2_predictions[routed_to_stage2]
    )

    # -----------------------------
    # END-TO-END METRICS
    # -----------------------------

    accuracy = accuracy_score(
        true_labels,
        final_predictions
    )

    macro_f1 = f1_score(
        true_labels,
        final_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    # -----------------------------
    # DISEASE DETECTION METRICS
    # -----------------------------

    actual_diseased = (
        true_labels != HEALTHY_INDEX
    )

    predicted_diseased = (
        final_predictions != HEALTHY_INDEX
    )

    disease_recall = recall_score(
        actual_diseased.astype(int),
        predicted_diseased.astype(int),
        zero_division=0
    )

    false_negatives = int(
        np.sum(
            actual_diseased & ~predicted_diseased
        )
    )

    false_positives = int(
        np.sum(
            ~actual_diseased & predicted_diseased
        )
    )

    # -----------------------------
    # ROUTING INFORMATION
    # -----------------------------

    routed_count = int(
        routed_to_stage2.sum()
    )

    healthy_routed_count = int(
        np.sum(
            (true_labels == HEALTHY_INDEX)
            & routed_to_stage2
        )
    )

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "disease_recall": disease_recall,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "routed_to_stage2": routed_count,
        "healthy_images_routed": healthy_routed_count
    })

    detailed_reports[threshold] = (
        classification_report(
            true_labels,
            final_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=class_names,
            zero_division=0
        )
    )

    print(f"\nThreshold: {threshold:.2f}")

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")

    print(
        f"Diseased Recall: {disease_recall * 100:.2f}%"
    )

    print("False Negatives:", false_negatives)
    print("False Positives:", false_positives)

    print("Images routed to Stage 2:", routed_count)

    print(
        "Healthy images routed:",
        healthy_routed_count
    )


# =====================================================
# SAVE RESULTS TO CSV
# =====================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "threshold_comparison.csv"
)

with open(
    csv_path,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# =====================================================
# IDENTIFY CANDIDATE THRESHOLDS
# =====================================================

best_f1_result = max(
    results,
    key=lambda item: item["macro_f1"]
)

best_accuracy_result = max(
    results,
    key=lambda item: item["accuracy"]
)

best_recall_result = max(
    results,
    key=lambda item: item["disease_recall"]
)


print("\n========== BEST CANDIDATE THRESHOLDS ==========")

print(
    "\nHighest Macro F1:",
    best_f1_result["threshold"]
)

print(
    "Macro F1:",
    round(best_f1_result["macro_f1"], 4)
)

print(
    "\nHighest Accuracy:",
    best_accuracy_result["threshold"]
)

print(
    "Accuracy:",
    round(best_accuracy_result["accuracy"] * 100, 2),
    "%"
)

print(
    "\nHighest Diseased Recall:",
    best_recall_result["threshold"]
)

print(
    "Diseased Recall:",
    round(best_recall_result["disease_recall"] * 100, 2),
    "%"
)


# =====================================================
# DISPLAY BEST MACRO F1 CLASSIFICATION REPORT
# =====================================================

best_threshold = best_f1_result["threshold"]

print(
    "\n========== CLASSIFICATION REPORT =========="
)

print(
    "Candidate threshold:",
    best_threshold
)

print(
    detailed_reports[best_threshold]
)


# =====================================================
# COMPLETION
# =====================================================

print("\n========================================")
print("THRESHOLD TUNING COMPLETED!")
print("Dataset used: Validation only")
print("Test dataset was not used.")
print("CSV saved:", csv_path)
print("Existing checkpoints were not modified.")
print("========================================")