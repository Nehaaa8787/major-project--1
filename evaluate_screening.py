
import os
import torch
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from data_loader import get_loaders
from model import XceptionScreening

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = "outputs/checkpoints/screening_best.pth"
THRESHOLD = 0.50

# Load test data
loaders = get_loaders("binary")
test_loader = loaders["test"]

# Load screening model
model = XceptionScreening().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

actual_labels = []
predicted_labels = []
diseased_probabilities = []
image_paths = []

# Evaluate
with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        diseased_probs = probabilities[:, 1]
        predictions = (
            diseased_probs >= THRESHOLD
        ).long()

        actual_labels.extend(labels.tolist())
        predicted_labels.extend(predictions.cpu().tolist())
        diseased_probabilities.extend(
            diseased_probs.cpu().tolist()
        )

# Collect test image paths
image_paths = [
    path for path, _ in test_loader.dataset.samples
]

print("\n========== STAGE 1 EVALUATION ==========")

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predicted_labels,
    labels=[0, 1],
    target_names=["healthy", "diseased"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
))

# Identify diseased leaves missed by screening
false_negatives = []

for i in range(len(actual_labels)):

    if actual_labels[i] == 1 and predicted_labels[i] == 0:

        false_negatives.append({
            "image": image_paths[i],
            "diseased_probability":
                round(diseased_probabilities[i] * 100, 2)
        })

print("\n========== FALSE NEGATIVES ==========")

if false_negatives:
    for item in false_negatives:
        print(item)
else:
    print("No diseased images were missed!")

# Save results
os.makedirs("outputs", exist_ok=True)

results = pd.DataFrame({
    "image": image_paths,
    "actual_label": actual_labels,
    "predicted_label": predicted_labels,
    "diseased_probability": diseased_probabilities
})

results.to_csv(
    "outputs/screening_test_results.csv",
    index=False
)

print("\nResults saved to:")
print("outputs/screening_test_results.csv")
