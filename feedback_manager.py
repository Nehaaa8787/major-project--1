import os
import csv
import uuid
import hashlib
import shutil

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

FEEDBACK_DIR = PROJECT_DIR / "feedback_dataset"
IMAGE_DIR = FEEDBACK_DIR / "images"

METADATA_FILE = FEEDBACK_DIR / "feedback_metadata.csv"

# Existing datasets used for duplicate checking.
REFERENCE_DIRS = [
    PROJECT_DIR / "dataset_final",
    PROJECT_DIR / "dataset_final_split"
]

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Target spot",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Lower Hamming distance means more similar.
NEAR_DUPLICATE_THRESHOLD = 6

CSV_FIELDS = [
    "record_id",
    "timestamp",
    "image_path",
    "sha256",
    "predicted_class",
    "predicted_confidence",
    "user_response",
    "corrected_class",
    "final_label",
    "label_status",
    "verification_status",
    "duplicate_status",
    "duplicate_matches",
    "source",
    "training_eligible"
]


# ============================================================
# INITIALIZE DIRECTORIES
# ============================================================

FEEDBACK_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

if not METADATA_FILE.exists():

    with open(
        METADATA_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()


# ============================================================
# VALIDATE CLASS
# ============================================================

def validate_class(class_name):

    if class_name not in CLASS_NAMES:

        raise ValueError(
            f"Invalid class: {class_name}\n"
            f"Expected one of: {CLASS_NAMES}"
        )


# ============================================================
# SHA-256 HASH
# ============================================================

def calculate_sha256(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(8192),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# PERCEPTUAL HASH (dHash)
# ============================================================

def calculate_phash(image_path):

    image = Image.open(image_path).convert("L")

    image = image.resize((9, 8))

    pixels = np.array(image)

    difference = pixels[:, 1:] > pixels[:, :-1]

    hash_value = 0

    for bit in difference.flatten():

        hash_value = (
            (hash_value << 1) | int(bit)
        )

    return hash_value


def hamming_distance(hash1, hash2):

    return bin(hash1 ^ hash2).count("1")


# ============================================================
# GET REFERENCE IMAGES
# ============================================================

def get_reference_images():

    images = []

    # Original and split datasets
    for root in REFERENCE_DIRS:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower()
                in SUPPORTED_EXTENSIONS
            ):

                images.append(path)

    # Previously collected feedback images
    if IMAGE_DIR.exists():

        for path in IMAGE_DIR.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower()
                in SUPPORTED_EXTENSIONS
            ):

                images.append(path)

    return images


# ============================================================
# DUPLICATE DETECTION
# ============================================================

def check_duplicates(new_image_path):

    new_sha = calculate_sha256(new_image_path)

    new_hash = calculate_phash(new_image_path)

    reference_images = get_reference_images()

    exact_matches = []
    near_matches = []

    for reference in reference_images:

        try:

            reference_sha = calculate_sha256(reference)

            # Exact duplicate
            if new_sha == reference_sha:

                exact_matches.append(str(reference))
                continue

            # Near duplicate
            reference_hash = calculate_phash(reference)

            distance = hamming_distance(
                new_hash,
                reference_hash
            )

            if distance <= NEAR_DUPLICATE_THRESHOLD:

                near_matches.append({
                    "path": str(reference),
                    "distance": distance
                })

        except Exception as error:

            print(
                f"Skipping unreadable reference "
                f"{reference}: {error}"
            )

    near_matches.sort(
        key=lambda item: item["distance"]
    )

    return {
        "sha256": new_sha,
        "exact_matches": exact_matches,
        "near_matches": near_matches[:5]
    }


# ============================================================
# SAVE METADATA
# ============================================================

def save_metadata(record):

    with open(
        METADATA_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writerow(record)


# ============================================================
# RECORD USER FEEDBACK
# ============================================================

def record_feedback(
    image_path,
    predicted_class,
    confidence,
    user_correct,
    corrected_class=None,
    source="user_upload"
):

    image_path = Path(image_path)

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:

        raise ValueError("Unsupported image format.")

    validate_class(predicted_class)

    if not 0 <= float(confidence) <= 1:

        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    # Determine feedback label.
    if user_correct:

        final_label = predicted_class

        user_response = "correct"

        label_status = "user_confirmed"

    else:

        if corrected_class is None:

            raise ValueError(
                "Provide corrected_class when "
                "user_correct is False."
            )

        validate_class(corrected_class)

        final_label = corrected_class

        user_response = "corrected"

        label_status = (
            "user_corrected_pending_verification"
        )

    # Generate record ID.
    record_id = str(uuid.uuid4())

    timestamp = datetime.now().isoformat(
        timespec="seconds"
    )

    # Duplicate checking.
    duplicate_result = check_duplicates(
        image_path
    )

    sha256 = duplicate_result["sha256"]

    exact_matches = duplicate_result["exact_matches"]

    near_matches = duplicate_result["near_matches"]

    # Exact duplicate: do not save another copy.
    if exact_matches:

        duplicate_status = "exact_duplicate_rejected"

        saved_path = ""

        print("\nExact duplicate detected.")
        print("Existing image:", exact_matches[0])
        print("Image was not saved again.")

    else:

        saved_name = (
            f"{record_id}{image_path.suffix.lower()}"
        )

        destination = IMAGE_DIR / saved_name

        shutil.copy2(
            image_path,
            destination
        )

        saved_path = str(destination)

        if near_matches:

            duplicate_status = (
                "near_duplicate_pending_review"
            )

        else:

            duplicate_status = "no_duplicate_detected"

    # Training eligibility is always false initially.
    # Independent verification is required.
    record = {

        "record_id": record_id,

        "timestamp": timestamp,

        "image_path": saved_path,

        "sha256": sha256,

        "predicted_class": predicted_class,

        "predicted_confidence": round(
            float(confidence),
            5
        ),

        "user_response": user_response,

        "corrected_class": (
            corrected_class if corrected_class else ""
        ),

        "final_label": final_label,

        "label_status": label_status,

        "verification_status": "pending",

        "duplicate_status": duplicate_status,

        "duplicate_matches": str(
            exact_matches if exact_matches else near_matches
        ),

        "source": source,

        "training_eligible": False
    }

    save_metadata(record)

    print("\n========== FEEDBACK RECORDED ==========")

    print("Record ID:", record_id)

    print("Predicted class:", predicted_class)

    print("Final feedback label:", final_label)

    print("Confidence:", confidence)

    print("Label status:", label_status)

    print("Duplicate status:", duplicate_status)

    print("Training eligible: False")

    print("=======================================")

    return record_id


# ============================================================
# VERIFY FEEDBACK
# ============================================================

def verify_feedback(
    record_id,
    verified_class,
    verifier="independent_reviewer",
    duplicate_reviewed=False
):

    validate_class(verified_class)

    with open(
        METADATA_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    found = False

    for record in records:

        if record["record_id"] != record_id:
            continue

        found = True

        if not record["image_path"]:

            raise ValueError(
                "This record has no saved image. "
                "It may be an exact duplicate."
            )

        if not Path(record["image_path"]).exists():

            raise FileNotFoundError(
                "Feedback image is missing."
            )

        if (
            record["duplicate_status"]
            == "near_duplicate_pending_review"
        ):

            if not duplicate_reviewed:

                raise ValueError(
                    "Review the near-duplicate match "
                    "before approving this image."
                )

            record["duplicate_status"] = (
                "near_duplicate_reviewed"
            )

        # Never allow an image near a validation/test
        # reference image into incremental training.
        matches = record["duplicate_matches"]

        if (
            "dataset_final_split\\val" in matches
            or "dataset_final_split\\test" in matches
            or "dataset_final_split/val" in matches
            or "dataset_final_split/test" in matches
        ):

            raise ValueError(
                "This image matches or resembles a "
                "validation/test image. It cannot be "
                "approved for training."
            )

        record["final_label"] = verified_class

        record["verification_status"] = "verified"

        record["label_status"] = "independently_verified"

        record["training_eligible"] = True

        record["verifier"] = verifier

        break

    if not found:

        raise ValueError(
            "Feedback record ID not found."
        )

    # Rewrite metadata with updated verification.
    updated_fields = CSV_FIELDS + ["verifier"]

    with open(
        METADATA_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=updated_fields
        )

        writer.writeheader()

        for record in records:

            writer.writerow(record)

    print("\nFeedback independently verified.")

    print("Record ID:", record_id)

    print("Verified class:", verified_class)

    print("Training eligible: True")


# ============================================================
# VIEW FEEDBACK SUMMARY
# ============================================================

def show_feedback_summary():

    with open(
        METADATA_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    print("\n========== FEEDBACK SUMMARY ==========")

    print("Total feedback records:", len(records))

    eligible = sum(
        record["training_eligible"] == "True"
        for record in records
    )

    pending = sum(
        record["verification_status"] == "pending"
        for record in records
    )

    duplicates = sum(
        record["duplicate_status"]
        == "exact_duplicate_rejected"
        for record in records
    )

    near_duplicates = sum(
        record["duplicate_status"]
        == "near_duplicate_pending_review"
        for record in records
    )

    print("Pending verification:", pending)

    print("Training eligible:", eligible)

    print("Exact duplicates rejected:", duplicates)

    print("Near duplicates awaiting review:", near_duplicates)

    print("======================================")


# ============================================================
# MAIN TEST
# ============================================================

if __name__ == "__main__":

    print("Feedback Manager initialized.")

    print("Feedback directory:", FEEDBACK_DIR)

    print("Metadata file:", METADATA_FILE)

    show_feedback_summary()