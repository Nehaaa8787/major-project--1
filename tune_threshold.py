
import torch
import pandas as pd
from sklearn.metrics import confusion_matrix

from data_loader import get_loaders
from model import XceptionScreening

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT = "outputs/checkpoints_8class/screening_8class_best.pth"

# Load validation data only
loaders = get_loaders("binary")
val_loader = loaders["val"]

# Load trained screening model
model = XceptionScreening(num_classes=2).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

actual = []
probabilities = []

# Get predictions
with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probs = torch.softmax(outputs, dim=1)[:, 1]

        actual.extend(labels.tolist())
        probabilities.extend(probs.cpu().tolist())

print("\n========== THRESHOLD ANALYSIS ==========")

results = []

thresholds = [
    0.20, 0.25, 0.30, 0.35,
    0.40, 0.45, 0.50, 0.55, 0.60
]

for threshold in thresholds:

    predicted = [
        1 if p >= threshold else 0
        for p in probabilities
    ]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    # F2 gives greater importance to recall
    f2 = (
        5 * precision * recall
        / max((4 * precision + recall), 1e-12)
    )

    accuracy = (tp + tn) / len(actual)

    results.append({
        "threshold": threshold,
        "accuracy": round(accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "diseased_recall": round(recall * 100, 2),
        "specificity": round(specificity * 100, 2),
        "F2_score": round(f2, 4),
        "false_negatives": fn,
        "false_positives": fp
    })

df = pd.DataFrame(results)

print(df.to_string(index=False))

df.to_csv(
    "outputs/threshold_analysis.csv",
    index=False
)

print("\nSaved: outputs/threshold_analysis.csv")
