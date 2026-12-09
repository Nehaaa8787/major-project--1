import os
from pathlib import Path
from functools import wraps

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify,
    send_file,
    abort
)

from feedback_storage import (
    get_feedback_summary
)

from feedback_verification import (
    initialize_verification,
    load_feedback_records,
    save_feedback_records,
    get_pending_records,
    get_same_image_records,
    get_distinct_labels,
    get_image_path,
    copy_image_to_destination,
    update_existing_fields,
    VERIFIED_DIR,
    REJECTED_DIR,
    CLASS_NAMES
)


# =====================================================
# 1. BLUEPRINT CONFIGURATION
# =====================================================

admin_bp = Blueprint(
    "cottonsense_admin",
    __name__,
    url_prefix="/admin"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================================
# 2. ADMIN AUTHENTICATION
# =====================================================

def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get("admin_logged_in"):

            if request.path.startswith("/admin/api/"):

                return jsonify({
                    "success": False,
                    "error": "Administrator login required."
                }), 401

            return redirect(url_for("admin_login"))

        return function(*args, **kwargs)

    return wrapper


# =====================================================
# 3. DASHBOARD
# =====================================================

@admin_bp.route("/dashboard")
@admin_required
def dashboard():

    initialize_verification()

    records, _ = load_feedback_records()

    pending_records = get_pending_records(records)

    summary = get_feedback_summary()

    # Convert image paths to browser-accessible URLs.
    for record in pending_records:

        record["preview_url"] = url_for(
            "cottonsense_admin.feedback_image",
            feedback_id=record.get("feedback_id")
        )

        record["display_label"] = (
            record.get("corrected_label") or "Not specified"
        )

    return render_template(
        "admin.html",
        logged_in=True,
        records=pending_records,
        summary=summary,
        class_names=CLASS_NAMES
    )


# =====================================================
# 4. DISPLAY FEEDBACK IMAGE
# =====================================================

@admin_bp.route("/image/<feedback_id>")
@admin_required
def feedback_image(feedback_id):

    records, _ = load_feedback_records()

    selected_record = next(
        (
            record for record in records
            if record.get("feedback_id") == feedback_id
        ),
        None
    )

    if selected_record is None:
        abort(404)

    image_path = get_image_path(selected_record)

    if image_path is None or not image_path.is_file():
        abort(404)

    # Only serve images belonging to feedback storage.
    image_path = image_path.resolve()

    allowed_directories = [
        path.resolve()
        for path in [
            BASE_DIR / "feedback_data" / "pending",
            BASE_DIR / "feedback_data" / "verified",
            BASE_DIR / "feedback_data" / "rejected"
        ]
    ]

    if not any(
        image_path.is_relative_to(directory)
        for directory in allowed_directories
    ):
        abort(403)

    return send_file(image_path)


# =====================================================
# 5. APPROVE FEEDBACK
# =====================================================

@admin_bp.route("/api/approve", methods=["POST"])
@admin_required
def approve_feedback():

    data = request.get_json(silent=True) or {}

    feedback_id = data.get("feedback_id")

    approved_label = data.get("approved_label")

    if not feedback_id or not approved_label:

        return jsonify({
            "success": False,
            "error": "Feedback ID and approved label are required."
        }), 400

    if approved_label not in CLASS_NAMES:

        return jsonify({
            "success": False,
            "error": "Invalid class label."
        }), 400

    records, fieldnames = load_feedback_records()

    selected_record = next(
        (
            record for record in records
            if record.get("feedback_id") == feedback_id
        ),
        None
    )

    if selected_record is None:

        return jsonify({
            "success": False,
            "error": "Feedback record not found."
        }), 404

    status = (
        selected_record.get("verification_status") or ""
    ).lower()

    if status not in ["pending", "pending_review"]:

        return jsonify({
            "success": False,
            "error": "This feedback has already been reviewed."
        }), 409

    image_path = get_image_path(selected_record)

    if image_path is None:

        return jsonify({
            "success": False,
            "error": "Original image could not be located."
        }), 404

    # Find all submissions belonging to this exact image.
    matching_records = get_same_image_records(
        records,
        selected_record
    )

    labels = get_distinct_labels(matching_records)

    # Conflicting submissions require an explicit
    # administrator choice.
    if len(labels) > 1 and approved_label not in labels:

        return jsonify({
            "success": False,
            "error": "Select one of the submitted labels to resolve the conflict.",
            "submitted_labels": labels
        }), 400

    destination_dir = VERIFIED_DIR / approved_label

    try:

        destination_path = copy_image_to_destination(
            selected_record,
            destination_dir
        )

        # Update all records for this image.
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

        save_feedback_records(records, fieldnames)

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

    return jsonify({
        "success": True,
        "message": "Feedback successfully verified.",
        "approved_label": approved_label,
        "verified_image": str(destination_path)
    })


# =====================================================
# 6. REJECT FEEDBACK
# =====================================================

@admin_bp.route("/api/reject", methods=["POST"])
@admin_required
def reject_feedback():

    data = request.get_json(silent=True) or {}

    feedback_id = data.get("feedback_id")

    if not feedback_id:

        return jsonify({
            "success": False,
            "error": "Feedback ID is required."
        }), 400

    records, fieldnames = load_feedback_records()

    selected_record = next(
        (
            record for record in records
            if record.get("feedback_id") == feedback_id
        ),
        None
    )

    if selected_record is None:

        return jsonify({
            "success": False,
            "error": "Feedback record not found."
        }), 404

    status = (
        selected_record.get("verification_status") or ""
    ).lower()

    if status not in ["pending", "pending_review"]:

        return jsonify({
            "success": False,
            "error": "This feedback has already been reviewed."
        }), 409

    matching_records = get_same_image_records(
        records,
        selected_record
    )

    try:

        destination_path = copy_image_to_destination(
            selected_record,
            REJECTED_DIR
        )

        for record in matching_records:

            update_existing_fields(
                record,
                fieldnames,
                {
                    "verification_status": "rejected",
                    "stored_path": str(destination_path)
                }
            )

        save_feedback_records(records, fieldnames)

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

    return jsonify({
        "success": True,
        "message": "Feedback rejected successfully."
    })


# =====================================================
# 7. ADMIN LOGOUT
# =====================================================

@admin_bp.route("/logout")
def logout():

    session.pop("admin_logged_in", None)

    return redirect(url_for("home"))