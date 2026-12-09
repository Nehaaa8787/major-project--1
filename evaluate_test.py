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


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

TEST_DIR = "dataset_final_split/test"

SCREENING_CHECKPOINT = (
    "outputs/checkpoints_8class/screening_8class_best.pth"
)

CLASSIFIER_CHECKPOINT = (
    "outputs/checkpoints_8class/gateprotonet_8class_best.pth"
)

OUTPUT_DIR = "outputs/test_analysis_8class"

THRESHOLD = 0.30
BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Dataset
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
    num_workers=0
)

class_names = dataset.classes
class_to_idx = dataset.class_to_idx

healthy_idx = class_to_idx["healthy"]
num_classes = len(class_names)

print("\nTEST IMAGES:", len(dataset))
print("CLASS MAPPING:", class_to_idx)


# Load models
screening_model = XceptionScreening(
    num_classes=2
).to(DEVICE)

classifier_model = GateProtoNet(
    num_classes=8,
    prototypes_per_class=3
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

if classifier_checkpoint.get("class_to_idx") != class_to_idx:
    raise ValueError("Classifier class mapping mismatch.")

screening_model.load_state_dict(
    screen_checkpoint["model_state_dict"]
)

classifier_model.load_state_dict(
    classifier_checkpoint["model_state_dict"]
)

screening_model.eval()
classifier_model.eval()


# Predictions
actual = []
final_predictions = []
screening_predictions = []
stage2_predictions = []
screening_probabilities = []
stage2_confidences = []

filenames = []

sample_index = 0

with torch.inference_mode():

    for images, labels in loader:

        images = images.to(DEVICE)

        # Stage 1
        screen_output = screening_model(images)

        screen_probs = torch.softmax(
            screen_output,
            dim=1
        )

        diseased_prob = screen_probs[:, 1]

        screen_pred = (
            diseased_prob >= THRESHOLD
        ).long()

        # Stage 2
        classifier_output = classifier_model(images)

        if isinstance(classifier_output, tuple):
            classifier_output = classifier_output[0]

        class_probs = torch.softmax(
            classifier_output,
            dim=1
        )

        class_pred = class_probs.argmax(dim=1)

        # Final prediction
        final_pred = class_pred.clone()

        final_pred[screen_pred == 0] = healthy_idx

        actual.extend(labels.tolist())

        final_predictions.extend(
            final_pred.cpu().tolist()
        )

        screening_predictions.extend(
            screen_pred.cpu().tolist()
        )

        stage2_predictions.extend(
            class_pred.cpu().tolist()
        )

        screening_probabilities.extend(
            diseased_prob.cpu().tolist()
        )

        stage2_confidences.extend(
            class_probs.max(dim=1)[0].cpu().tolist()
        )

        for _ in range(len(labels)):
            filenames.append(
                dataset.samples[sample_index][0]
            )
            sample_index += 1


actual = np.array(actual)
final_predictions = np.array(final_predictions)

# Final metrics
accuracy = accuracy_score(
    actual,
    final_predictions
)

macro_f1 = f1_score(
    actual,
    final_predictions,
    average="macro",
    zero_division=0
)

report = classification_report(
    actual,
    final_predictions,
    labels=list(range(num_classes)),
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    actual,
    final_predictions,
    labels=list(range(num_classes))
)

print("\n" + "=" * 60)
print("FINAL EIGHT-CLASS TEST RESULTS")
print("=" * 60)

print("Threshold:", THRESHOLD)
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT:\n")
print(report)

print("\nCONFUSION MATRIX:\n")
print(matrix)


# Save classification report
with open(
    os.path.join(
        OUTPUT_DIR,
        "test_classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# Save confusion matrix
np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "test_confusion_matrix.csv"
    ),
    matrix,
    delimiter=",",
    fmt="%d"
)


# Save individual predictions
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
        "stage2_prediction",
        "stage2_confidence",
        "correct"
    ])

    for i in range(len(actual)):

        writer.writerow([
            filenames[i],
            class_names[actual[i]],
            class_names[final_predictions[i]],
            round(screening_probabilities[i], 5),
            class_names[stage2_predictions[i]],
            round(stage2_confidences[i], 5),
            int(actual[i] == final_predictions[i])
        ])


# Save misclassified images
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
        "stage1_diseased_probability",
        "stage2_prediction"
    ])

    for i in range(len(actual)):

        if actual[i] != final_predictions[i]:

            writer.writerow([
                filenames[i],
                class_names[actual[i]],
                class_names[final_predictions[i]],
                round(screening_probabilities[i], 5),
                class_names[stage2_predictions[i]]
            ])


print("\nResults saved in:", OUTPUT_DIR)
print("\nTEST EVALUATION COMPLETED!")