import os
import csv
import torch
import numpy as np

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from model import XceptionScreening
from gateprotonet import GateProtoNet


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_DIR = "dataset_final_split/val"

SCREENING_CHECKPOINT = (
    "outputs/checkpoints_8class/screening_8class_best.pth"
)

CLASSIFIER_CHECKPOINT = (
    "outputs/checkpoints_8class/gateprotonet_8class_best.pth"
)

OUTPUT_DIR = "outputs/validation_analysis_8class"

BATCH_SIZE = 16
CURRENT_THRESHOLD = 0.30

THRESHOLDS = [
    round(x, 2) for x in np.arange(0.20, 0.801, 0.05)
]

HEALTHY_NAME = "healthy"


# ============================================================
# SETUP
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n" + "=" * 65)
print("EIGHT-CLASS COTTON DISEASE VALIDATION ANALYSIS")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# DATASET
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = dataset.classes
class_to_idx = dataset.class_to_idx

NUM_CLASSES = len(class_names)
HEALTHY_IDX = class_to_idx[HEALTHY_NAME]

print("\nValidation images:", len(dataset))
print("Number of classes:", NUM_CLASSES)
print("\nClass mapping:")

for idx, name in enumerate(class_names):
    print(f"{idx}: {name}")

if NUM_CLASSES != 8:
    raise ValueError(
        f"Expected 8 classes, but found {NUM_CLASSES}."
    )


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    return checkpoint


def extract_state_dict(checkpoint):
    possible_keys = [
        "model_state_dict",
        "state_dict",
        "model",
        "net"
    ]

    for key in possible_keys:
        if isinstance(checkpoint, dict) and key in checkpoint:
            if isinstance(checkpoint[key], dict):
                return checkpoint[key]

    return checkpoint


screening_checkpoint = load_checkpoint(
    SCREENING_CHECKPOINT
)

classifier_checkpoint = load_checkpoint(
    CLASSIFIER_CHECKPOINT
)

# Verify checkpoint class mapping if metadata is available.
for name, checkpoint in [
    ("Screening", screening_checkpoint),
    ("Classifier", classifier_checkpoint)
]:
    saved_mapping = checkpoint.get("class_to_idx")

    if saved_mapping is not None and name == "Classifier":
        if saved_mapping != class_to_idx:
            raise ValueError(
                "Classifier checkpoint class mapping does not "
                "match the validation dataset."
            )


# ============================================================
# INITIALIZE MODELS
# ============================================================

screening_model = XceptionScreening(
    num_classes=2
).to(DEVICE)

classifier_model = GateProtoNet(
    num_classes=8,
    prototypes_per_class=3
).to(DEVICE)

screening_model.load_state_dict(
    extract_state_dict(screening_checkpoint)
)

classifier_model.load_state_dict(
    extract_state_dict(classifier_checkpoint)
)

screening_model.eval()
classifier_model.eval()

print("\nBoth models loaded successfully.")


# ============================================================
# RUN BOTH MODELS ON THE COMPLETE VALIDATION SET
# ============================================================

all_labels = []
screening_probabilities = []
screening_predictions = []

classifier_probabilities = []
classifier_predictions = []

all_filenames = []

sample_index = 0

print("\nRunning validation predictions...")

with torch.inference_mode():

    for images, labels in loader:

        images = images.to(DEVICE)

        # Stage 1: Healthy vs Diseased
        screening_logits = screening_model(images)

        screening_probs = torch.softmax(
            screening_logits,
            dim=1
        )

        # Stage 2: Eight-class classification
        classifier_output = classifier_model(images)

        if isinstance(classifier_output, tuple):
            classifier_logits = classifier_output[0]
        else:
            classifier_logits = classifier_output

        classifier_probs = torch.softmax(
            classifier_logits,
            dim=1
        )

        all_labels.extend(labels.numpy().tolist())

        screening_probabilities.extend(
            screening_probs.cpu().numpy().tolist()
        )

        screening_predictions.extend(
            screening_probs.argmax(dim=1).cpu().numpy().tolist()
        )

        classifier_probabilities.extend(
            classifier_probs.cpu().numpy().tolist()
        )

        classifier_predictions.extend(
            classifier_probs.argmax(dim=1).cpu().numpy().tolist()
        )

        batch_size = len(labels)

        for i in range(batch_size):
            image_path = dataset.samples[sample_index][0]
            all_filenames.append(image_path)
            sample_index += 1


y_true = np.array(all_labels)

screening_probabilities = np.array(
    screening_probabilities
)

screening_predictions = np.array(
    screening_predictions
)

classifier_probabilities = np.array(
    classifier_probabilities
)

classifier_predictions = np.array(
    classifier_predictions
)

# Binary ground truth:
# 0 = Healthy
# 1 = Diseased

y_binary_true = (
    y_true != HEALTHY_IDX
).astype(int)

disease_probabilities = screening_probabilities[:, 1]

print("Predictions completed.")


# ============================================================
# SAVE STAGE 1 PREDICTIONS
# ============================================================

stage1_csv = os.path.join(
    OUTPUT_DIR,
    "stage1_validation_predictions.csv"
)

with open(stage1_csv, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "actual_class",
        "true_binary_label",
        "healthy_probability",
        "diseased_probability",
        "predicted_binary_at_0.50"
    ])

    for i in range(len(y_true)):

        predicted_binary = int(
            disease_probabilities[i] >= CURRENT_THRESHOLD
        )

        writer.writerow([
            all_filenames[i],
            class_names[y_true[i]],
            y_binary_true[i],
            round(screening_probabilities[i][0], 5),
            round(screening_probabilities[i][1], 5),
            predicted_binary
        ])


# ============================================================
# STAGE 2 ONLY EVALUATION
# ============================================================

stage2_accuracy = accuracy_score(
    y_true,
    classifier_predictions
)

stage2_macro_f1 = f1_score(
    y_true,
    classifier_predictions,
    average="macro",
    zero_division=0
)

stage2_matrix = confusion_matrix(
    y_true,
    classifier_predictions,
    labels=list(range(NUM_CLASSES))
)

stage2_report = classification_report(
    y_true,
    classifier_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0
)

print("\n" + "=" * 65)
print("STAGE 2 ONLY RESULTS")
print("=" * 65)

print("Accuracy:", round(stage2_accuracy * 100, 2), "%")
print("Macro F1:", round(stage2_macro_f1, 4))
print("\nClassification Report:\n")
print(stage2_report)

with open(
    os.path.join(
        OUTPUT_DIR,
        "stage2_only_classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:
    file.write(stage2_report)

np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "stage2_only_confusion_matrix.csv"
    ),
    stage2_matrix,
    delimiter=",",
    fmt="%d"
)

# Save individual Stage 2 predictions.
with open(
    os.path.join(
        OUTPUT_DIR,
        "stage2_only_validation_predictions.csv"
    ),
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "actual_class",
        "predicted_class",
        "confidence",
        "correct"
    ])

    for i in range(len(y_true)):

        writer.writerow([
            all_filenames[i],
            class_names[y_true[i]],
            class_names[classifier_predictions[i]],
            round(
                classifier_probabilities[i].max(),
                5
            ),
            int(
                y_true[i] == classifier_predictions[i]
            )
        ])


# ============================================================
# THRESHOLD COMPARISON
# ============================================================

threshold_results = []

print("\n" + "=" * 65)
print("SCREENING THRESHOLD COMPARISON")
print("=" * 65)

for threshold in THRESHOLDS:

    # Stage 1 prediction:
    # 0 = Healthy, 1 = Diseased

    binary_predictions = (
        disease_probabilities >= threshold
    ).astype(int)

    # Stage 1 metrics
    binary_accuracy = accuracy_score(
        y_binary_true,
        binary_predictions
    )

    binary_macro_f1 = f1_score(
        y_binary_true,
        binary_predictions,
        average="macro",
        zero_division=0
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_binary_true,
            binary_predictions,
            labels=[0, 1],
            zero_division=0
        )
    )

    healthy_precision = precision[0]
    healthy_recall = recall[0]
    healthy_f1 = f1[0]

    diseased_precision = precision[1]
    diseased_recall = recall[1]
    diseased_f1 = f1[1]

    # End-to-end prediction:
    # If Stage 1 says healthy, final prediction is healthy.
    # Otherwise, use Stage 2 prediction.

    end_to_end_predictions = (
        classifier_predictions.copy()
    )

    end_to_end_predictions[
        binary_predictions == 0
    ] = HEALTHY_IDX

    end_accuracy = accuracy_score(
        y_true,
        end_to_end_predictions
    )

    end_macro_f1 = f1_score(
        y_true,
        end_to_end_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    # Diseased images incorrectly screened as healthy.
    false_negatives = int(
        np.sum(
            (y_binary_true == 1) &
            (binary_predictions == 0)
        )
    )

    # Healthy images incorrectly screened as diseased.
    false_positives = int(
        np.sum(
            (y_binary_true == 0) &
            (binary_predictions == 1)
        )
    )

    threshold_results.append([
        threshold,
        binary_accuracy,
        binary_macro_f1,
        healthy_precision,
        healthy_recall,
        healthy_f1,
        diseased_precision,
        diseased_recall,
        diseased_f1,
        false_negatives,
        false_positives,
        end_accuracy,
        end_macro_f1
    ])

    # Save end-to-end confusion matrix for this threshold.
    matrix = confusion_matrix(
        y_true,
        end_to_end_predictions,
        labels=list(range(NUM_CLASSES))
    )

    matrix_filename = (
        f"end_to_end_confusion_threshold_{threshold:.2f}.csv"
    )

    np.savetxt(
        os.path.join(OUTPUT_DIR, matrix_filename),
        matrix,
        delimiter=",",
        fmt="%d"
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Stage1 Accuracy: {binary_accuracy * 100:.2f}% | "
        f"Diseased Recall: {diseased_recall:.4f} | "
        f"End-to-End Accuracy: {end_accuracy * 100:.2f}% | "
        f"End-to-End Macro F1: {end_macro_f1:.4f} | "
        f"False Negatives: {false_negatives}"
    )


# ============================================================
# SAVE THRESHOLD COMPARISON CSV
# ============================================================

threshold_csv = os.path.join(
    OUTPUT_DIR,
    "threshold_comparison.csv"
)

with open(
    threshold_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "threshold",
        "stage1_accuracy",
        "stage1_macro_f1",
        "healthy_precision",
        "healthy_recall",
        "healthy_f1",
        "diseased_precision",
        "diseased_recall",
        "diseased_f1",
        "diseased_false_negatives",
        "healthy_false_positives",
        "end_to_end_accuracy",
        "end_to_end_macro_f1"
    ])

    writer.writerows(threshold_results)


# ============================================================
# MISCLASSIFIED IMAGES AT CURRENT THRESHOLD
# ============================================================

current_binary_predictions = (
    disease_probabilities >= CURRENT_THRESHOLD
).astype(int)

current_final_predictions = (
    classifier_predictions.copy()
)

current_final_predictions[
    current_binary_predictions == 0
] = HEALTHY_IDX

misclassified_csv = os.path.join(
    OUTPUT_DIR,
    "misclassified_at_0.30.csv"
)

with open(
    misclassified_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "actual_class",
        "predicted_class",
        "stage1_diseased_probability",
        "stage2_predicted_class",
        "stage2_confidence",
        "error_type"
    ])

    for i in range(len(y_true)):

        if y_true[i] == current_final_predictions[i]:
            continue

        if (
            y_binary_true[i] == 1
            and current_binary_predictions[i] == 0
        ):
            error_type = "Stage 1 false healthy"

        elif (
            y_binary_true[i] == 0
            and current_binary_predictions[i] == 1
        ):
            error_type = "Healthy image screened as diseased"

        else:
            error_type = "Stage 2 wrong class"

        writer.writerow([
            all_filenames[i],
            class_names[y_true[i]],
            class_names[current_final_predictions[i]],
            round(disease_probabilities[i], 5),
            class_names[classifier_predictions[i]],
            round(
                classifier_probabilities[i].max(),
                5
            ),
            error_type
        ])


# ============================================================
# FINAL SUMMARY
# ============================================================

best_macro_row = max(
    threshold_results,
    key=lambda row: row[12]
)

best_recall_row = max(
    threshold_results,
    key=lambda row: row[8]
)

print("\n" + "=" * 65)
print("VALIDATION ANALYSIS COMPLETED")
print("=" * 65)

print("\nStage 2 only accuracy:",
      round(stage2_accuracy * 100, 2), "%")

print("Stage 2 only macro F1:",
      round(stage2_macro_f1, 4))

print("\nBest end-to-end macro F1 threshold:",
      best_macro_row[0])

print("End-to-end macro F1:",
      round(best_macro_row[12], 4))

print("\nHighest diseased recall threshold:",
      best_recall_row[0])

print("Diseased recall:",
      round(best_recall_row[8], 4))

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nImportant files:")
print("- threshold_comparison.csv")
print("- stage2_only_classification_report.txt")
print("- stage2_only_confusion_matrix.csv")
print("- misclassified_at_0.50.csv")
print("- stage1_validation_predictions.csv")

print("\nDo not begin incremental training until the")
print("threshold and validation errors have been reviewed.")
print("=" * 65)