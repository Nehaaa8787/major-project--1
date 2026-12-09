
import os
import csv
import uuid
import hashlib
import shutil

from datetime import datetime
from pathlib import Path
from PIL import Image


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

FEEDBACK_DIR = BASE_DIR / "feedback_data"

PENDING_DIR = FEEDBACK_DIR / "pending"
VERIFIED_DIR = FEEDBACK_DIR / "verified"
REJECTED_DIR = FEEDBACK_DIR / "rejected"

LOG_FILE = FEEDBACK_DIR / "feedback_log.csv"

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

CSV_FIELDS = [
    "feedback_id",
    "timestamp",
    "image_filename",
    "image_hash",
    "predicted_label",
    "corrected_label",
    "feedback_type",
    "stage1_prediction",
    "stage2_prediction",
    "final_status",
    "verification_status",
    "duplicate_status",
    "conflict_status",
    "stored_path",
    "model_version"
]


# =====================================================
# 2. INITIALIZE STORAGE
# =====================================================

def initialize_feedback_storage():

    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:

        (VERIFIED_DIR / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

    if not LOG_FILE.exists():

        with open(
            LOG_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS
            )

            writer.writeheader()

    print("Feedback storage initialized successfully.")


# =====================================================
# 3. IMAGE HASH
# =====================================================

def calculate_image_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4096),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# =====================================================
# 4. READ FEEDBACK RECORDS
# =====================================================

def read_feedback_records():

    initialize_feedback_storage()

    with open(
        LOG_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        return list(reader)


# =====================================================
# 5. FIND DUPLICATE IMAGE
# =====================================================

def find_duplicate(image_hash):

    records = read_feedback_records()

    for row in records:

        if row.get("image_hash") == image_hash:

            return row

    return None


# =====================================================
# 6. VALIDATE LABEL
# =====================================================

def validate_label(label):

    if label not in CLASS_NAMES:

        raise ValueError(
            f"Unsupported class: {label}"
        )


# =====================================================
# 7. VALIDATE IMAGE
# =====================================================

def validate_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(image_path)

    try:

        with Image.open(image_path) as image:

            image.verify()

    except Exception as error:

        raise ValueError(
            f"Invalid image: {error}"
        )

    return image_path


# =====================================================
# 8. SAVE FEEDBACK
# =====================================================

def save_feedback(
    image_path,
    predicted_label,
    corrected_label,
    feedback_type,
    stage1_prediction="unknown",
    stage2_prediction="unknown",
    final_status="unknown",
    model_version="v1"
):

    initialize_feedback_storage()

    image_path = validate_image(image_path)

    validate_label(predicted_label)
    validate_label(corrected_label)

    if feedback_type not in ["confirmed", "corrected"]:

        raise ValueError(
            "feedback_type must be confirmed or corrected."
        )

    image_hash = calculate_image_hash(image_path)

    duplicate = find_duplicate(image_hash)

    feedback_id = str(uuid.uuid4())

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    original_filename = image_path.name

    # -------------------------------------------------
    # DUPLICATE IMAGE
    # -------------------------------------------------

    if duplicate:

        duplicate_status = "Duplicate"

        stored_path = duplicate.get("stored_path", "")

        previous_label = duplicate.get("corrected_label", "")

        conflict_status = (
            "Conflict"
            if previous_label != corrected_label
            else "No Conflict"
        )

        verification_status = (
            "pending_review"
            if conflict_status == "Conflict"
            else "pending"
        )

        print("\nDuplicate image detected.")

        print(
            "Existing feedback ID:",
            duplicate.get("feedback_id")
        )

        if conflict_status == "Conflict":

            print(
                "WARNING: Conflicting labels detected."
            )

            print(
                "Manual review is required."
            )

        else:

            print(
                "Same label submitted previously."
            )

        print(
            "No additional image copy created."
        )

    # -------------------------------------------------
    # NEW IMAGE
    # -------------------------------------------------

    else:

        duplicate_status = "New"

        conflict_status = "No Conflict"

        verification_status = "pending"

        extension = image_path.suffix.lower()

        if not extension:
            extension = ".jpg"

        stored_filename = (
            feedback_id + extension
        )

        destination = PENDING_DIR / stored_filename

        shutil.copy2(
            image_path,
            destination
        )

        stored_path = str(destination)

        print("\nNew image stored successfully.")

    # -------------------------------------------------
    # CREATE RECORD
    # -------------------------------------------------

    record = {

        "feedback_id": feedback_id,

        "timestamp": timestamp,

        "image_filename": original_filename,

        "image_hash": image_hash,

        "predicted_label": predicted_label,

        "corrected_label": corrected_label,

        "feedback_type": feedback_type,

        "stage1_prediction": stage1_prediction,

        "stage2_prediction": stage2_prediction,

        "final_status": final_status,

        "verification_status": verification_status,

        "duplicate_status": duplicate_status,

        "conflict_status": conflict_status,

        "stored_path": stored_path,

        "model_version": model_version

    }

    # -------------------------------------------------
    # APPEND RECORD
    # -------------------------------------------------

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writerow(record)

    print("\nFeedback recorded successfully.")

    print("Feedback ID:", feedback_id)

    print("Predicted label:", predicted_label)

    print("Submitted label:", corrected_label)

    print("Duplicate status:", duplicate_status)

    print("Conflict status:", conflict_status)

    print("Verification:", verification_status)

    return {

        "success": True,

        "duplicate": duplicate is not None,

        "conflict": conflict_status == "Conflict",

        "feedback_id": feedback_id,

        "verification_status": verification_status,

        "stored_path": stored_path

    }


# =====================================================
# 9. FEEDBACK SUMMARY
# =====================================================

def get_feedback_summary():

    records = read_feedback_records()

    summary = {

        "total": len(records),

        "pending": 0,

        "pending_review": 0,

        "verified": 0,

        "rejected": 0,

        "duplicates": 0,

        "conflicts": 0

    }

    for record in records:

        status = (
            record.get("verification_status") or ""
        ).lower()

        if status == "pending":
            summary["pending"] += 1

        elif status == "pending_review":
            summary["pending_review"] += 1

        elif status == "verified":
            summary["verified"] += 1

        elif status == "rejected":
            summary["rejected"] += 1

        if record.get("duplicate_status") == "Duplicate":
            summary["duplicates"] += 1

        if record.get("conflict_status") == "Conflict":
            summary["conflicts"] += 1

    return summary


# =====================================================
# 10. INITIALIZE WHEN RUN DIRECTLY
# =====================================================

if __name__ == "__main__":

    initialize_feedback_storage()

    print("\nFeedback storage module is ready.")

    print("\nCurrent feedback summary:")

    print(get_feedback_summary())
