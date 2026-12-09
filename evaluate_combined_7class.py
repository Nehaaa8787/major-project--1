
import os
import csv
import torch
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from model import XceptionScreening
from gateprotonet import GateProtoNet


# =====================================================
# CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TEST_DIR = "dataset_final_split/test"

SCREENING_CHECKPOINT = (
    "outputs/checkpoints_7class/screening_7class_best.pth"
)

CLASSIFIER_CHECKPOINT = (
    "outputs/checkpoints_7class/gateprotonet_7class_best.pth"
)

OUTPUT_DIR = "outputs/test_analysis_7class"

NUM_CLASSES = 7
PROTOTYPES_PER_CLASS = 3

# Initial threshold; tune separately using validation data.
THRESHOLD = 0.50

BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# DEVICE INFORMATION
# =====================================================

print("\n==============================================")
print("SEVEN-CLASS COMBINED MODEL EVALUATION")
print("==============================================")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# DATASET
# =====================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

class_names = dataset.classes
class_to_idx = dataset.class_to_idx

healthy_idx = class_to_idx["healthy"]

assert len(class_names) == NUM_CLASSES, (
    f"Expected {NUM_CLASSES} classes, "
    f"but found {len(class_names)}"
)

print("\nTEST IMAGES:", len(dataset))
print("CLASS MAPPING:", class_to_idx)

print("\nScreening threshold:", THRESHOLD)


# =====================================================
# CHECKPOINT FILES
# =====================================================

for path in [
    SCREENING_CHECKPOINT,
    CLASSIFIER_CHECKPOINT
]:

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )


# =====================================================
# LOAD MODELS
# =====================================================

screening_model = XceptionScreening(
    num_classes=2
).to(DEVICE)

classifier_model = GateProtoNet(
    num_classes=NUM_CLASSES,
    prototypes_per_class=PROTOTYPES_PER_CLASS
).to(DEVICE)


screen_checkpoint = torch.load(
    SCREENING_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

classifier_checkpoint = torch.load(
    CLASSIFIER_CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)


# Verify binary screening mapping
expected_binary_mapping = {
    "healthy": 0,
    "diseased": 1
}

if screen_checkpoint.get("class_mapping") != expected_binary_mapping:
    raise ValueError(
        "Screening checkpoint mapping mismatch!"
    )


# Verify multiclass mapping
if classifier_checkpoint.get("class_to_idx") != class_to_idx:
    raise ValueError(
        "Classifier class mapping mismatch!\n"
        f"Checkpoint: {classifier_checkpoint.get('class_to_idx')}\n"
        f"Dataset: {class_to_idx}"
    )

if classifier_checkpoint.get("num_classes") != NUM_CLASSES:
    raise ValueError(
        "Classifier number of classes mismatch!"
    )

if classifier_checkpoint.get(
    "prototypes_per_class"
) != PROTOTYPES_PER_CLASS:
    raise ValueError(
        "Prototype configuration mismatch!"
    )


screening_model.load_state_dict(
    screen_checkpoint["model_state_dict"]
)

classifier_model.load_state_dict(
    classifier_checkpoint["model_state_dict"]
)

screening_model.eval()
classifier_model.eval()

print("\nBoth seven-class checkpoints loaded successfully.")


# =====================================================
# PREDICTION STORAGE
# =====================================================

actual = []
final_predictions = []

screening_actual = []
screening_predictions = []

stage2_predictions = []

screening_probabilities = []
stage2_confidences = []

filenames = []

# Track images sent to Stage 2
stage2_routed_indices = []


# =====================================================
# SEQUENTIAL TWO-STAGE EVALUATION
# =====================================================

sample_index = 0

with torch.inference_mode():

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        batch_size = labels.size(0)

        # =============================================
        # STAGE 1: BINARY SCREENING
        # =============================================

        screen_output = screening_model(images)

        screen_probs = torch.softmax(
            screen_output,
            dim=1
        )

        diseased_prob = screen_probs[:, 1]

        screen_pred = (
            diseased_prob >= THRESHOLD
        ).long()

        # Actual binary labels:
        # 0 = Healthy
        # 1 = Diseased

        actual_binary = (
            labels != healthy_idx
        ).long()

        # =============================================
        # INITIALIZE FINAL PREDICTIONS
        # =============================================

        # Images rejected by screening are classified
        # as healthy in the final pipeline.

        final_pred = torch.full(
            (batch_size,),
            healthy_idx,
            dtype=torch.long,
            device=DEVICE
        )

        # Stage 2 predictions are stored separately.
        # -1 means Stage 2 was not executed.

        stage2_pred = torch.full(
            (batch_size,),
            -1,
            dtype=torch.long,
            device=DEVICE
        )

        stage2_conf = torch.full(
            (batch_size,),
            float("nan"),
            dtype=torch.float32,
            device=DEVICE
        )

        # =============================================
        # STAGE 2: ONLY DISEASED-SCREENED IMAGES
        # =============================================

        diseased_indices = torch.where(
            screen_pred == 1
        )[0]

        if len(diseased_indices) > 0:

            diseased_images = images[
                diseased_indices
            ]

            classifier_output = classifier_model(
                diseased_images
            )

            if isinstance(classifier_output, tuple):
                logits = classifier_output[0]
            else:
                logits = classifier_output

            class_probs = torch.softmax(
                logits,
                dim=1
            )

            class_pred = class_probs.argmax(
                dim=1
            )

            class_conf = class_probs.max(
                dim=1
            ).values

            # Insert Stage 2 predictions into final results
            final_pred[diseased_indices] = class_pred

            stage2_pred[diseased_indices] = class_pred

            stage2_conf[diseased_indices] = class_conf

            # Store global sample indices
            for local_index in diseased_indices.cpu().tolist():

                stage2_routed_indices.append(
                    sample_index + local_index
                )

        # =============================================
        # STORE RESULTS
        # =============================================

        actual.extend(
            labels.tolist()
        )

        final_predictions.extend(
            final_pred.cpu().tolist()
        )

        screening_actual.extend(
            actual_binary.tolist()
        )

        screening_predictions.extend(
            screen_pred.cpu().tolist()
        )

        screening_probabilities.extend(
            diseased_prob.cpu().tolist()
        )

        stage2_predictions.extend(
            stage2_pred.cpu().tolist()
        )

        stage2_confidences.extend(
            stage2_conf.cpu().tolist()
        )

        for local_index in range(batch_size):

            filenames.append(
                dataset.samples[
                    sample_index + local_index
                ][0]
            )

        sample_index += batch_size


# =====================================================
# CONVERT TO NUMPY ARRAYS
# =====================================================

actual = np.array(actual)

final_predictions = np.array(
    final_predictions
)

screening_actual = np.array(
    screening_actual
)

screening_predictions = np.array(
    screening_predictions
)

screening_probabilities = np.array(
    screening_probabilities
)

stage2_predictions = np.array(
    stage2_predictions
)

stage2_confidences = np.array(
    stage2_confidences
)


# =====================================================
# STAGE 1: SCREENING EVALUATION
# =====================================================

screen_accuracy = accuracy_score(
    screening_actual,
    screening_predictions
)

screen_f1 = f1_score(
    screening_actual,
    screening_predictions,
    average="macro",
    zero_division=0
)

screen_report = classification_report(
    screening_actual,
    screening_predictions,
    labels=[0, 1],
    target_names=["Healthy", "Diseased"],
    zero_division=0
)

screen_matrix = confusion_matrix(
    screening_actual,
    screening_predictions,
    labels=[0, 1]
)


print("\n" + "=" * 60)
print("STAGE 1: BINARY SCREENING RESULTS")
print("=" * 60)

print("Threshold:", THRESHOLD)

print(
    "Screening Accuracy:",
    round(screen_accuracy * 100, 2),
    "%"
)

print(
    "Screening Macro F1:",
    round(screen_f1, 4)
)

print("\nSCREENING CLASSIFICATION REPORT:\n")
print(screen_report)

print("\nSCREENING CONFUSION MATRIX:\n")
print(screen_matrix)


# =====================================================
# STAGE 2: CONDITIONAL CLASSIFICATION EVALUATION
# =====================================================

routed_indices = np.array(
    stage2_routed_indices,
    dtype=int
)

if len(routed_indices) > 0:

    stage2_actual = actual[routed_indices]

    stage2_routed_predictions = (
        stage2_predictions[routed_indices]
    )

    stage2_accuracy = accuracy_score(
        stage2_actual,
        stage2_routed_predictions
    )

    stage2_f1 = f1_score(
        stage2_actual,
        stage2_routed_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    stage2_report = classification_report(
        stage2_actual,
        stage2_routed_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=class_names,
        zero_division=0
    )

    stage2_matrix = confusion_matrix(
        stage2_actual,
        stage2_routed_predictions,
        labels=list(range(NUM_CLASSES))
    )

else:

    stage2_accuracy = 0.0
    stage2_f1 = 0.0

    stage2_report = "No images were routed to Stage 2."

    stage2_matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=int
    )


print("\n" + "=" * 60)
print("STAGE 2: CLASSIFICATION ON ROUTED IMAGES")
print("=" * 60)

print("Images routed to Stage 2:", len(routed_indices))

if len(routed_indices) > 0:

    print(
        "Conditional Accuracy:",
        round(stage2_accuracy * 100, 2),
        "%"
    )

    print(
        "Conditional Macro F1:",
        round(stage2_f1, 4)
    )

print("\nSTAGE 2 CLASSIFICATION REPORT:\n")
print(stage2_report)

print("\nSTAGE 2 CONFUSION MATRIX:\n")
print(stage2_matrix)


# =====================================================
# FINAL COMBINED PIPELINE EVALUATION
# =====================================================

accuracy = accuracy_score(
    actual,
    final_predictions
)

macro_f1 = f1_score(
    actual,
    final_predictions,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

report = classification_report(
    actual,
    final_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    actual,
    final_predictions,
    labels=list(range(NUM_CLASSES))
)


print("\n" + "=" * 60)
print("FINAL SEVEN-CLASS COMBINED TEST RESULTS")
print("=" * 60)

print("Screening Threshold:", THRESHOLD)

print("Total Test Images:", len(actual))

print(
    "Final Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print(
    "Final Macro F1:",
    round(macro_f1, 4)
)

print("\nFINAL CLASSIFICATION REPORT:\n")
print(report)

print("\nFINAL CONFUSION MATRIX:\n")
print(matrix)


# =====================================================
# SAVE REPORTS
# =====================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "stage1_screening_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(screen_report)


with open(
    os.path.join(
        OUTPUT_DIR,
        "stage2_conditional_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(stage2_report)


with open(
    os.path.join(
        OUTPUT_DIR,
        "combined_classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# =====================================================
# SAVE CONFUSION MATRICES
# =====================================================

np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "stage1_confusion_matrix.csv"
    ),
    screen_matrix,
    delimiter=",",
    fmt="%d"
)


np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "stage2_conditional_confusion_matrix.csv"
    ),
    stage2_matrix,
    delimiter=",",
    fmt="%d"
)


np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "combined_confusion_matrix.csv"
    ),
    matrix,
    delimiter=",",
    fmt="%d"
)


# =====================================================
# SAVE INDIVIDUAL PREDICTIONS
# =====================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "test_predictions.csv"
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
        "stage1_diseased_probability",
        "stage1_prediction",
        "stage2_prediction",
        "stage2_confidence",
        "correct"
    ])

    for i in range(len(actual)):

        if stage2_predictions[i] == -1:
            stage2_name = "Not executed"
            stage2_confidence = ""
        else:
            stage2_name = class_names[
                stage2_predictions[i]
            ]

            stage2_confidence = round(
                stage2_confidences[i],
                5
            )

        screen_name = (
            "Diseased"
            if screening_predictions[i] == 1
            else "Healthy"
        )

        writer.writerow([
            filenames[i],
            class_names[actual[i]],
            class_names[final_predictions[i]],
            round(screening_probabilities[i], 5),
            screen_name,
            stage2_name,
            stage2_confidence,
            int(actual[i] == final_predictions[i])
        ])


# =====================================================
# SAVE MISCLASSIFIED IMAGES
# =====================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "test_misclassified.csv"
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
        "stage1_prediction",
        "stage1_diseased_probability",
        "stage2_prediction"
    ])

    for i in range(len(actual)):

        if actual[i] != final_predictions[i]:

            if stage2_predictions[i] == -1:
                stage2_name = "Not executed"
            else:
                stage2_name = class_names[
                    stage2_predictions[i]
                ]

            screen_name = (
                "Diseased"
                if screening_predictions[i] == 1
                else "Healthy"
            )

            writer.writerow([
                filenames[i],
                class_names[actual[i]],
                class_names[final_predictions[i]],
                screen_name,
                round(screening_probabilities[i], 5),
                stage2_name
            ])


# =====================================================
# SAVE SUMMARY
# =====================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "evaluation_summary.csv"
    ),
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "evaluation",
        "accuracy",
        "macro_f1",
        "threshold",
        "number_of_images"
    ])

    writer.writerow([
        "Stage 1 Screening",
        screen_accuracy,
        screen_f1,
        THRESHOLD,
        len(actual)
    ])

    writer.writerow([
        "Stage 2 Conditional",
        stage2_accuracy,
        stage2_f1,
        THRESHOLD,
        len(routed_indices)
    ])

    writer.writerow([
        "Combined Pipeline",
        accuracy,
        macro_f1,
        THRESHOLD,
        len(actual)
    ])


# =====================================================
# COMPLETION
# =====================================================

print("\n" + "=" * 60)
print("SEVEN-CLASS COMBINED EVALUATION COMPLETED!")
print("=" * 60)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- stage1_screening_report.txt")
print("- stage2_conditional_report.txt")
print("- combined_classification_report.txt")
print("- stage1_confusion_matrix.csv")
print("- stage2_conditional_confusion_matrix.csv")
print("- combined_confusion_matrix.csv")
print("- test_predictions.csv")
print("- test_misclassified.csv")
print("- evaluation_summary.csv")

print("\nTEST EVALUATION COMPLETED!")