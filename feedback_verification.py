
import csv
import hashlib
import os
import shutil
import subprocess

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEEDBACK_DIR = BASE_DIR / "feedback_data"

PENDING_DIR = FEEDBACK_DIR / "pending"
VERIFIED_DIR = FEEDBACK_DIR / "verified"
REJECTED_DIR = FEEDBACK_DIR / "rejected"

CSV_PATH = FEEDBACK_DIR / "feedback_log.csv"

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]

# Only these columns are essential.
# Other columns are optional and will be preserved if present.

REQUIRED_FIELDS = [
    "feedback_id",
    "image_filename",
    "corrected_label",
    "verification_status"
]


# ============================================================
# INITIALIZATION
# ============================================================

def initialize_verification():

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    PENDING_DIR.mkdir(parents=True, exist_ok=True)
    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:

        (VERIFIED_DIR / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

    if not CSV_PATH.exists():

        print("\nFeedback log not found:")
        print(CSV_PATH)

        return False

    print("\nFeedback verification initialized successfully.")

    return True


# ============================================================
# CSV OPERATIONS
# ============================================================

def load_feedback_records():

    with open(
        CSV_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("Feedback CSV is empty or invalid.")

        fieldnames = list(reader.fieldnames)

        missing_fields = [
            field for field in REQUIRED_FIELDS
            if field not in fieldnames
        ]

        if missing_fields:

            raise ValueError(
                "Essential columns missing from feedback CSV: "
                + ", ".join(missing_fields)
            )

        records = list(reader)

    return records, fieldnames


def save_feedback_records(records, fieldnames):

    temporary_path = CSV_PATH.with_name(
        CSV_PATH.stem + "_temporary.csv"
    )

    try:

        with open(
            temporary_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )

            writer.writeheader()
            writer.writerows(records)

        # Replace original only after successful writing.
        os.replace(temporary_path, CSV_PATH)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


def update_existing_fields(record, fieldnames, updates):

    for key, value in updates.items():

        if key in fieldnames:
            record[key] = value


# ============================================================
# IMAGE PATH RESOLUTION
# ============================================================

def get_image_path(record):

    stored_path = (
        record.get("stored_path") or ""
    ).strip()

    if stored_path:

        path = Path(stored_path)

        if not path.is_absolute():
            path = BASE_DIR / path

        if path.is_file():
            return path

    filename = (
        record.get("image_filename") or ""
    ).strip()

    if not filename:
        return None

    # Check pending directory.
    candidate = PENDING_DIR / filename

    if candidate.is_file():
        return candidate

    # Check verified directories.
    for class_name in CLASS_NAMES:

        candidate = VERIFIED_DIR / class_name / filename

        if candidate.is_file():
            return candidate

    # Check rejected directory.
    candidate = REJECTED_DIR / filename

    if candidate.is_file():
        return candidate

    # Search pending recursively.
    matches = list(PENDING_DIR.rglob(filename))

    if matches:
        return matches[0]

    return None


# ============================================================
# IMAGE HASH
# ============================================================

def calculate_image_hash(image_path):

    hasher = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


def get_record_hash(record):

    image_hash = (
        record.get("image_hash") or ""
    ).strip()

    if image_hash:
        return image_hash

    image_path = get_image_path(record)

    if image_path is None:
        return None

    return calculate_image_hash(image_path)


# ============================================================
# IMAGE PREVIEW
# ============================================================

def preview_image(record):

    image_path = get_image_path(record)

    if image_path is None:

        print("\nImage file could not be located.")

        print(
            "Filename:",
            record.get("image_filename")
        )

        print(
            "Stored path:",
            record.get("stored_path", "Not available")
        )

        return False

    print("\nOpening image:")
    print(image_path)

    try:

        if os.name == "nt":

            os.startfile(str(image_path))

        elif os.uname().sysname == "Darwin":

            subprocess.Popen(["open", str(image_path)])

        else:

            subprocess.Popen(["xdg-open", str(image_path)])

        return True

    except Exception as error:

        print("\nCould not open image automatically.")
        print("Error:", error)
        print("Open manually:", image_path)

        return False


# ============================================================
# PENDING FEEDBACK
# ============================================================

def get_pending_records(records):

    pending = []

    for record in records:

        status = (
            record.get("verification_status") or ""
        ).strip().lower()

        if status in ("pending", "pending_review"):

            pending.append(record)

    return pending


def display_pending_feedback(records):

    pending = get_pending_records(records)

    print("\n" + "=" * 65)
    print("                 PENDING FEEDBACK")
    print("=" * 65)

    if not pending:

        print("\nNo pending feedback available.")

        return

    for index, record in enumerate(pending, start=1):

        print(f"\n[{index}]")

        print(
            "Feedback ID:",
            record.get("feedback_id")
        )

        print(
            "Image:",
            record.get("image_filename")
        )

        print(
            "Predicted label:",
            record.get("predicted_label", "Not available")
        )

        print(
            "Submitted label:",
            record.get("corrected_label")
        )

        print(
            "Stage 1:",
            record.get("stage1_prediction", "Not available")
        )

        print(
            "Stage 2:",
            record.get("stage2_prediction", "Not available")
        )

        print(
            "Final status:",
            record.get("final_status", "Not available")
        )

        print(
            "Duplicate status:",
            record.get("duplicate_status", "Not available")
        )

        print(
            "Conflict status:",
            record.get("conflict_status", "Not available")
        )

        print(
            "Verification:",
            record.get("verification_status")
        )

    print("\n" + "=" * 65)
    print("Total pending records:", len(pending))


# ============================================================
# DUPLICATE AND CONFLICT CHECKING
# ============================================================

def get_same_image_records(records, selected_record):

    selected_hash = get_record_hash(selected_record)

    selected_id = selected_record.get("feedback_id")

    if not selected_hash:

        # Without a hash, only process the selected record.
        return [selected_record]

    matching_records = []

    for record in records:

        record_hash = get_record_hash(record)

        if record_hash == selected_hash:

            matching_records.append(record)

    if not matching_records:

        matching_records = [
            record for record in records
            if record.get("feedback_id") == selected_id
        ]

    return matching_records


def get_distinct_labels(records):

    labels = []

    for record in records:

        label = (
            record.get("corrected_label") or ""
        ).strip()

        if label and label not in labels:

            labels.append(label)

    return labels


# ============================================================
# SAFE IMAGE COPYING
# ============================================================

def copy_image_to_destination(record, destination_dir):

    source_path = get_image_path(record)

    if source_path is None:

        raise FileNotFoundError(
            "Original image could not be found."
        )

    destination_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_hash = calculate_image_hash(source_path)

    filename = source_path.name

    destination_path = destination_dir / filename

    # Avoid overwriting existing files.
    if destination_path.exists():

        existing_hash = calculate_image_hash(
            destination_path
        )

        if existing_hash == image_hash:

            return destination_path

        destination_path = destination_dir / (
            f"{source_path.stem}_{image_hash[:10]}"
            f"{source_path.suffix}"
        )

    if destination_path.exists():

        existing_hash = calculate_image_hash(
            destination_path
        )

        if existing_hash == image_hash:

            return destination_path

        raise FileExistsError(
            "A different file already exists at the destination."
        )

    shutil.copy2(
        source_path,
        destination_path
    )

    return destination_path


# ============================================================
# APPROVE FEEDBACK
# ============================================================

def approve_feedback(records, fieldnames, selected_record):

    matching_records = get_same_image_records(
        records,
        selected_record
    )

    labels = get_distinct_labels(
        matching_records
    )

    if not labels:

        print("\nCannot approve: corrected label is missing.")

        return

    print("\nChecking submissions for this image...")

    # Resolve conflicting labels manually.
    if len(labels) > 1:

        print("\nWARNING: CONFLICT DETECTED!")

        print(
            "Different labels were submitted "
            "for the same image:"
        )

        for index, label in enumerate(labels, start=1):

            print(f"{index}. {label}")

        print("\nChoose the correct label after inspecting the image.")

        choice = input(
            "\nEnter correct label number (0 to cancel): "
        ).strip()

        if choice == "0":

            print("Approval cancelled.")

            return

        if not choice.isdigit():

            print("Invalid selection.")

            return

        choice = int(choice)

        if choice < 1 or choice > len(labels):

            print("Invalid selection.")

            return

        approved_label = labels[choice - 1]

    else:

        approved_label = labels[0]

    if approved_label not in CLASS_NAMES:

        print("\nInvalid class label:")
        print(approved_label)

        return

    print("\nSelected class:", approved_label)

    confirmation = input(
        "Confirm approval? (y/n): "
    ).strip().lower()

    if confirmation != "y":

        print("Approval cancelled.")

        return

    destination_dir = VERIFIED_DIR / approved_label

    try:

        destination_path = copy_image_to_destination(
            selected_record,
            destination_dir
        )

    except Exception as error:

        print("\nCould not copy image.")
        print("Error:", error)

        print("No feedback records were updated.")

        return

    # Update all records for this exact image.
    for record in matching_records:

        submitted_label = (
            record.get("corrected_label") or ""
        ).strip()

        if submitted_label == approved_label:

            update_existing_fields(
                record,
                fieldnames,
                {
                    "verification_status": "verified",
                    "conflict_status": (
                        "Resolved"
                        if len(labels) > 1
                        else "No Conflict"
                    ),
                    "stored_path": str(destination_path)
                }
            )

        else:

            update_existing_fields(
                record,
                fieldnames,
                {
                    "verification_status": "rejected",
                    "conflict_status": (
                        "Resolved - Different label rejected"
                    )
                }
            )

    try:

        save_feedback_records(
            records,
            fieldnames
        )

    except Exception as error:

        print("\nCSV update failed.")
        print("The copied image has been preserved.")
        print("Image location:", destination_path)
        print("Error:", error)

        return

    print("\n" + "=" * 55)
    print("             FEEDBACK APPROVED")
    print("=" * 55)

    print("Approved label:", approved_label)
    print("Verified image:", destination_path)

    print(
        "Verified submissions:",
        sum(
            1 for record in matching_records
            if (
                record.get("corrected_label") or ""
            ).strip() == approved_label
        )
    )

    print("\nOriginal image preserved successfully.")


# ============================================================
# REJECT FEEDBACK
# ============================================================

def reject_feedback(records, fieldnames, selected_record):

    matching_records = get_same_image_records(
        records,
        selected_record
    )

    print("\nYou are about to reject this feedback.")

    confirmation = input(
        "Are you sure? (y/n): "
    ).strip().lower()

    if confirmation != "y":

        print("Rejection cancelled.")

        return

    try:

        destination_path = copy_image_to_destination(
            selected_record,
            REJECTED_DIR
        )

    except Exception as error:

        print("\nCould not copy image to rejected folder.")
        print("Error:", error)

        return

    for record in matching_records:

        update_existing_fields(
            record,
            fieldnames,
            {
                "verification_status": "rejected",
                "stored_path": str(destination_path)
            }
        )

    try:

        save_feedback_records(
            records,
            fieldnames
        )

    except Exception as error:

        print("\nCSV update failed.")
        print("Rejected image copy preserved at:")
        print(destination_path)
        print("Error:", error)

        return

    print("\nFeedback rejected successfully.")

    print("Rejected image:", destination_path)

    print("Original image preserved.")


# ============================================================
# REVIEW FEEDBACK
# ============================================================

def review_feedback():

    records, fieldnames = load_feedback_records()

    pending = get_pending_records(records)

    if not pending:

        print("\nNo pending feedback to review.")

        return

    display_pending_feedback(records)

    selection = input(
        "\nEnter feedback number to review (0 to return): "
    ).strip()

    if selection == "0":

        return

    if not selection.isdigit():

        print("Invalid input.")

        return

    selection = int(selection)

    if selection < 1 or selection > len(pending):

        print("Invalid feedback number.")

        return

    selected_record = pending[selection - 1]

    print("\n" + "=" * 60)
    print("                 REVIEW FEEDBACK")
    print("=" * 60)

    print(
        "Feedback ID:",
        selected_record.get("feedback_id")
    )

    print(
        "Image:",
        selected_record.get("image_filename")
    )

    print(
        "Predicted label:",
        selected_record.get("predicted_label", "Not available")
    )

    print(
        "Submitted label:",
        selected_record.get("corrected_label")
    )

    print(
        "Verification status:",
        selected_record.get("verification_status")
    )

    image_opened = preview_image(selected_record)

    if not image_opened:

        print(
            "\nWarning: Image could not be opened. "
            "Approval and rejection are disabled."
        )

        return

    print("\nInspect the image before deciding.")

    print("\n1. Approve feedback")
    print("2. Reject feedback")
    print("3. Return to main menu")

    choice = input("\nEnter choice: ").strip()

    if choice == "1":

        approve_feedback(
            records,
            fieldnames,
            selected_record
        )

    elif choice == "2":

        reject_feedback(
            records,
            fieldnames,
            selected_record
        )

    elif choice == "3":

        return

    else:

        print("Invalid choice.")


# ============================================================
# VERIFICATION SUMMARY
# ============================================================

def show_verification_summary():

    records, _ = load_feedback_records()

    counts = {
        "pending": 0,
        "pending_review": 0,
        "verified": 0,
        "rejected": 0,
        "other": 0
    }

    for record in records:

        status = (
            record.get("verification_status") or ""
        ).strip().lower()

        if status in counts:

            counts[status] += 1

        else:

            counts["other"] += 1

    print("\n" + "=" * 55)
    print("             VERIFICATION SUMMARY")
    print("=" * 55)

    print("Pending:", counts["pending"])

    print("Pending review:", counts["pending_review"])

    print("Verified:", counts["verified"])

    print("Rejected:", counts["rejected"])

    print("Other statuses:", counts["other"])

    print("=" * 55)


# ============================================================
# MAIN MENU
# ============================================================

def main():

    if not initialize_verification():

        return

    while True:

        print("\n\n")

        print("=" * 60)
        print("       COTTON DISEASE FEEDBACK VERIFICATION")
        print("=" * 60)

        print("1. View pending feedback")

        print("2. Review and verify feedback")

        print("3. View verification summary")

        print("4. Exit")

        try:

            choice = input(
                "\nEnter your choice: "
            ).strip()

        except (KeyboardInterrupt, EOFError):

            print("\nExiting feedback verification.")

            break

        try:

            if choice == "1":

                records, _ = load_feedback_records()

                display_pending_feedback(records)

            elif choice == "2":

                review_feedback()

            elif choice == "3":

                show_verification_summary()

            elif choice == "4":

                print("\nExiting feedback verification.")

                break

            else:

                print("\nInvalid choice. Try again.")

        except Exception as error:

            print("\nAn error occurred:")

            print(error)

            print(
                "\nNo intentional deletion of original "
                "feedback records or images has occurred."
            )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
