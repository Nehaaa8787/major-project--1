import os
import torch
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image

from model import XceptionScreening
from gateprotonet import GateProtoNet

from feedback_collection import collect_feedback


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_CLASSES = 7
PROTOTYPES_PER_CLASS = 3

SCREENING_PATH = (
    "outputs/checkpoints_7class/"
    "screening_7class_best.pth"
)

CLASSIFIER_PATH = (
    "outputs/checkpoints_7class_updated/"
    "gateprotonet_7class_updated_best.pth"
)

SCREENING_THRESHOLD = 0.19
SECOND_OPINION_THRESHOLD = 0.05

MODEL_VERSION = "v1"


# =====================================================
# 2. CLASS MAPPING
# =====================================================

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

EXPECTED_BINARY_MAPPING = {
    "healthy": 0,
    "diseased": 1
}


# =====================================================
# 3. IMAGE TRANSFORMATION
# =====================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================================
# 4. CHECK MODEL CHECKPOINTS
# =====================================================

for path in [SCREENING_PATH, CLASSIFIER_PATH]:

    if not os.path.isfile(path):

        raise FileNotFoundError(
            f"Model checkpoint not found: {path}"
        )


# =====================================================
# 5. LOAD STAGE 1: XCEPTION SCREENING
# =====================================================


screening_model = XceptionScreening(
    num_classes=2
).to(DEVICE)

screen_checkpoint = torch.load(
    SCREENING_PATH,
    map_location=DEVICE,
    weights_only=True
)

checkpoint_binary_mapping = (
    screen_checkpoint.get("class_mapping")
)

if checkpoint_binary_mapping is not None:

    if checkpoint_binary_mapping != EXPECTED_BINARY_MAPPING:

        raise ValueError(
            "Binary screening checkpoint mapping mismatch!"
        )

if "model_state_dict" not in screen_checkpoint:

    raise KeyError(
        "Stage 1 checkpoint does not contain model_state_dict."
    )

screening_model.load_state_dict(
    screen_checkpoint["model_state_dict"]
)

screening_model.eval()


# =====================================================
# 6. LOAD STAGE 2: GATEPROTONET
# =====================================================


classifier_model = GateProtoNet(
    num_classes=NUM_CLASSES,
    prototypes_per_class=PROTOTYPES_PER_CLASS
).to(DEVICE)

classifier_checkpoint = torch.load(
    CLASSIFIER_PATH,
    map_location=DEVICE,
    weights_only=True
)

checkpoint_classes = classifier_checkpoint.get(
    "class_names"
)

if checkpoint_classes != CLASS_NAMES:

    raise ValueError(
        "Seven-class mapping mismatch!\n"
        f"Checkpoint: {checkpoint_classes}\n"
        f"Expected: {CLASS_NAMES}"
    )

if classifier_checkpoint.get("num_classes") != NUM_CLASSES:

    raise ValueError(
        "Number of classes in checkpoint does not match!"
    )

if classifier_checkpoint.get(
    "prototypes_per_class"
) != PROTOTYPES_PER_CLASS:

    raise ValueError(
        "Prototype configuration mismatch!"
    )

classifier_model.load_state_dict(
    classifier_checkpoint["model_state_dict"]
)

classifier_model.eval()


# =====================================================
# 7. SYSTEM INFORMATION
# =====================================================


print("\nSupported classes:")

for index, name in enumerate(CLASS_NAMES):

    print(f"{index}: {name}")




# =====================================================
# 8. PREDICTION FUNCTION
# =====================================================

def predict_image(image_path):

    if not os.path.isfile(image_path):

        print("\nImage file not found:", image_path)

        return None

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

    except Exception as error:

        print("\nUnable to read image:", error)

        return None

    image_tensor = transform(
        image
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        # =============================================
        # STAGE 1: SCREENING
        # =============================================

        screening_logits = screening_model(
            image_tensor
        )

        screening_probabilities = F.softmax(
            screening_logits,
            dim=1
        )

        healthy_probability = (
            screening_probabilities[0, 0].item()
        )

        diseased_probability = (
            screening_probabilities[0, 1].item()
        )

        print("\n========== STAGE 1: SCREENING ==========")

        print(
            f"Healthy probability: "
            f"{healthy_probability * 100:.2f}%"
        )

        print(
            f"Diseased probability: "
            f"{diseased_probability * 100:.2f}%"
        )

        # =============================================
        # STAGE 1 ROUTING
        # =============================================

        if diseased_probability < SECOND_OPINION_THRESHOLD:

            print("\nScreening result: HEALTHY")

            print("\n========== FINAL RESULT ==========")

            print("Prediction: HEALTHY COTTON LEAF")

            print(
                f"Confidence: "
                f"{healthy_probability * 100:.2f}%"
            )

            return {
                "status": "Healthy",
                "prediction": "healthy",
                "stage1_prediction": "healthy",
                "stage2_prediction": None,
                "confidence": healthy_probability,
                "screening_probability": diseased_probability,
                "class_probabilities": {},
                "prototype_similarities": {}
            }

        elif diseased_probability < SCREENING_THRESHOLD:

            screening_prediction = "uncertain"

            print("\nScreening result: UNCERTAIN")

        

        else:

            screening_prediction = "diseased"

            print("\nScreening result: DISEASED")

        

        # =============================================
        # STAGE 2: CLASSIFICATION
        # =============================================

        logits, similarities = classifier_model(
            image_tensor
        )

        probabilities = F.softmax(
            logits,
            dim=1
        )

        predicted_index = probabilities.argmax(
            dim=1
        ).item()

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = probabilities[
            0,
            predicted_index
        ].item()

        # =============================================
        # DISPLAY CLASS PROBABILITIES
        # =============================================

        print(
            "\n========== STAGE 2: CLASSIFICATION =========="
        )

        print("Predicted class:", predicted_class)

        print(
            f"Classification confidence: "
            f"{confidence * 100:.2f}%"
        )

        print("\nClass probabilities:")

        class_probabilities = {}

        for index, class_name in enumerate(CLASS_NAMES):

            probability = probabilities[
                0,
                index
            ].item()

            class_probabilities[class_name] = probability

            print(
                f"{class_name}: "
                f"{probability * 100:.2f}%"
            )

        # =============================================
        # PROTOTYPE EVIDENCE
        # =============================================

        print(
            "\n========== PROTOTYPE EVIDENCE =========="
        )

        prototype_similarities = {}

        for index, class_name in enumerate(CLASS_NAMES):

            best_similarity = (
                similarities[0, index].max().item()
            )

            prototype_similarities[class_name] = (
                best_similarity
            )

            print(
                f"{class_name}: "
                f"{best_similarity:.4f}"
            )

        # =============================================
        # STAGE AGREEMENT CHECK
        # =============================================

        if (
            screening_prediction == "diseased"
            and predicted_class == "healthy"
        ):

            final_status = "Uncertain"

            print("\nWARNING: MODEL DISAGREEMENT!")

            print("Stage 1: Diseased")

            print("Stage 2: Healthy")

            print(
                "Final status: UNCERTAIN - "
                "MANUAL INSPECTION REQUIRED"
            )

        else:

            final_status = (
                "Healthy"
                if predicted_class == "healthy"
                else "Diseased"
            )

            print("\n========== FINAL RESULT ==========")

            print("Prediction:", predicted_class)

            print(
                f"Confidence: "
                f"{confidence * 100:.2f}%"
            )

            print("Status:", final_status.upper())

        # =============================================
        # RETURN PREDICTION INFORMATION
        # =============================================

        return {

            "status": final_status,

            "prediction": predicted_class,

            "stage1_prediction": screening_prediction,

            "stage2_prediction": predicted_class,

            "confidence": confidence,

            "screening_probability": diseased_probability,

            "class_probabilities": class_probabilities,

            "prototype_similarities": prototype_similarities
        }


# =====================================================
# 9. USER FEEDBACK INTEGRATION
# =====================================================

def handle_user_feedback(image_path, result):

    if result is None:
        return None

    predicted_label = result["prediction"]

    if predicted_label not in CLASS_NAMES:

        print("\nFeedback unavailable.")

        return None

    # Only one feedback heading is printed here.
    # The Yes/No question is handled by collect_feedback().

    print("\n==========================================")
    print("             USER FEEDBACK")
    print("==========================================")

    print("Stage 1 result:", result["stage1_prediction"])

    print("Stage 2 prediction:", result["stage2_prediction"])

    print("Final status:", result["status"])

    if result["status"] == "Uncertain":

        print(
            "\nThe two models disagree."
        )

        print(
            "Please inspect the image carefully "
            "before submitting feedback."
        )

    try:

        feedback_result = collect_feedback(

            image_path=image_path,

            predicted_label=predicted_label,

            model_version=MODEL_VERSION,

            stage1_prediction=result["stage1_prediction"],

            stage2_prediction=(
                result["stage2_prediction"]
                if result["stage2_prediction"] is not None
                else "not_run"
            ),

            final_status=result["status"]
        )

        return feedback_result

    except Exception as error:

        print(
            "\nFeedback submission failed:",
            error
        )

        return None


# =====================================================
# 10. RUN PREDICTION
# =====================================================

if __name__ == "__main__":

    image_path = input(
        "\nEnter cotton leaf image path: "
    ).strip().strip('"')

    result = predict_image(image_path)

    if result is not None:

        handle_user_feedback(
            image_path=image_path,
            result=result
        )

        print("\nPrediction process completed.")