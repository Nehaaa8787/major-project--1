import chatbot
print("CHATBOT MODULE LOCATION:", chatbot.__file__)

from chatbot_integrated import build_context, ask_gemini

import inspect

print("CHATBOT MODULE:", chatbot.__file__)
print("BUILD_CONTEXT SIGNATURE:", inspect.signature(build_context))
print("BUILD_CONTEXT SOURCE:", inspect.getsourcefile(build_context))

print("CHATBOT MODULE:", chatbot.__file__)

print(
    "BUILD_CONTEXT SIGNATURE:",
    inspect.signature(chatbot.build_context)
)

print(
    "BUILD_CONTEXT SOURCE:",
    inspect.getsource(chatbot.build_context)
)

import os
import sys
import subprocess

from pathlib import Path
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, session
)

from werkzeug.utils import secure_filename
from PIL import Image
from dotenv import load_dotenv


# ==========================================
# BASE DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv(BASE_DIR / ".env")


# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "development-secret-key"
)


# ==========================================
# PROJECT PATHS
# ==========================================

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


# ==========================================
# ADMIN CONFIGURATION
# ==========================================

ADMIN_PASSWORD = os.environ.get(
    "COTTONSENSE_ADMIN_PASSWORD",
    "admin123"
)


# ==========================================
# DISEASE CLASS NAMES
# ==========================================

CLASS_NAMES = [
    "Alternaria Leaf Spot",
    "Powdery Mildew",
    "Verticillium Wilt",
    "bacterial_blight",
    "curl_virus",
    "fussarium_wilt",
    "healthy"
]


# ==========================================
# DISEASE INFORMATION
# ==========================================

DISEASE_INFO = {

    "Alternaria Leaf Spot": {
        "description": "A fungal disease that causes circular leaf spots and necrotic lesions.",
        "symptoms": [
            "Circular brown spots",
            "Dark concentric rings",
            "Yellowing around lesions"
        ],
        "management": "Remove severely infected leaves, maintain field sanitation and follow recommended fungicide practices."
    },

    "Powdery Mildew": {
        "description": "A fungal disease characterized by powder-like white growth on leaf surfaces.",
        "symptoms": [
            "White powdery patches",
            "Leaf yellowing",
            "Premature leaf drying"
        ],
        "management": "Improve air circulation, monitor disease development and follow recommended fungicide practices."
    },

    "Verticillium Wilt": {
        "description": "A soil-borne fungal disease affecting the vascular system of cotton plants.",
        "symptoms": [
            "Yellowing between leaf veins",
            "Leaf wilting",
            "Brown vascular discoloration"
        ],
        "management": "Use resistant varieties where available and follow crop rotation and field sanitation practices."
    },

    "bacterial_blight": {
        "description": "A bacterial disease affecting cotton leaves, stems and sometimes bolls.",
        "symptoms": [
            "Angular water-soaked spots",
            "Dark necrotic lesions",
            "Leaf blighting"
        ],
        "management": "Use healthy seeds, resistant varieties and appropriate field sanitation practices."
    },

    "curl_virus": {
        "description": "A viral disease associated with leaf curling and abnormal plant growth.",
        "symptoms": [
            "Upward or downward leaf curling",
            "Vein thickening",
            "Reduced plant growth"
        ],
        "management": "Monitor whitefly populations, remove infected plants where appropriate and use recommended preventive measures."
    },

    "fussarium_wilt": {
        "description": "A soil-borne fungal disease that interferes with water movement in the plant.",
        "symptoms": [
            "Leaf yellowing",
            "Wilting",
            "Vascular browning"
        ],
        "management": "Use suitable resistant varieties, maintain field hygiene and follow recommended crop rotation practices."
    },

    "healthy": {
        "description": "A cotton leaf without visible symptoms of the diseases represented in the model.",
        "symptoms": [
            "Relatively uniform green colour",
            "Normal leaf structure",
            "No prominent disease lesions"
        ],
        "management": "Continue regular monitoring and maintain appropriate crop management practices."
    }
}


# ==========================================
# FILE VALIDATION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# ADMIN AUTHENTICATION
# ==========================================

def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))

        return function(*args, **kwargs)

    return wrapper


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def welcome():

    return render_template("welcome.html")


@app.route("/home")
def home():

    return render_template("home.html")


# ==========================================
# DISEASE LIBRARY
# ==========================================

@app.route("/diseases")
def diseases():

    return render_template(
        "diseases.html",
        diseases=DISEASE_INFO
    )


# ==========================================
# DETECTION PAGE
# ==========================================

@app.route("/detection")
def detection():

    return render_template("detection.html")


# ==========================================
# IMAGE ANALYSIS AND PREDICTION
# ==========================================

@app.route("/analyze", methods=["POST"])
def analyze():

    if "image" not in request.files:

        return jsonify({
            "error": "Please select a cotton leaf image."
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "error": "No image selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "error": "Only JPG, JPEG and PNG images are supported."
        }), 400

    filename = secure_filename(file.filename)

    save_name = f"{os.urandom(8).hex()}_{filename}"

    image_path = UPLOAD_FOLDER / save_name

    try:

        image = Image.open(file.stream).convert("RGB")

        image.save(image_path)

    except Exception:

        return jsonify({
            "error": "Invalid image file."
        }), 400

    try:

        # Existing two-stage prediction pipeline.
        from predict import predict_image

        result = predict_image(str(image_path))

        if not isinstance(result, dict):

            raise RuntimeError(
                "The prediction function did not return a result."
            )

        prediction = result.get(
            "prediction",
            "Unknown"
        )

        stage1 = result.get(
            "stage1_prediction",
            "Not available"
        )

        stage2 = result.get("stage2_prediction")

        confidence = result.get(
            "confidence",
            0
        )

        if hasattr(confidence, "item"):
            confidence = confidence.item()

        confidence = float(confidence)

        if confidence <= 1:
            confidence *= 100

        probabilities = result.get(
            "class_probabilities",
            {}
        )

        similarities = result.get(
            "prototype_similarities",
            {}
        )

        # Convert tensor/numpy values to ordinary numbers.
        def clean_values(values):

            cleaned = {}

            for key, value in values.items():

                if hasattr(value, "item"):
                    value = value.item()

                cleaned[str(key)] = round(
                    float(value),
                    4
                )

            return cleaned

        response = {

            "status": result.get(
                "status",
                "Completed"
            ),

            "prediction": prediction,

            "stage1_prediction": stage1,

            "stage2_prediction": stage2,

            "confidence": round(
                confidence,
                2
            ),

            "class_probabilities": clean_values(
                probabilities
            ),

            "prototype_similarities": clean_values(
                similarities
            ),

            "image_url": url_for(
                "static",
                filename=f"uploads/{save_name}"
            )
        }

        # Save latest prediction for chatbot and feedback.
        session["last_prediction"] = {

            "prediction": prediction,

            "stage1_prediction": stage1,

            "stage2_prediction": stage2,

            "status": response["status"],

            "image_path": str(image_path)

        }

        # Clear old chatbot conversation for a new image.
        session.pop("cottonsense_chat_history", None)

        return jsonify(response)

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({

            "error": (
                "The prediction could not be completed. "
                "Check that both model checkpoints are available "
                "and the prediction modules are correctly configured."
            ),

            "details": str(error)

        }), 500


# ==========================================
# USER FEEDBACK
# ==========================================

@app.route("/feedback", methods=["POST"])
def feedback():

    data = request.get_json(silent=True) or {}

    last = session.get("last_prediction")

    if not last:

        return jsonify({
            "error": "Please analyze an image first."
        }), 400

    answer = data.get("answer")

    corrected_label = data.get("corrected_label")

    if answer not in ["yes", "no"]:

        return jsonify({
            "error": "Invalid feedback."
        }), 400

    predicted_label = last["prediction"]

    if answer == "yes":

        feedback_type = "confirmed"

        corrected_label = predicted_label

    else:

        feedback_type = "corrected"

        if corrected_label not in CLASS_NAMES:

            return jsonify({
                "error": "Please select a valid correction."
            }), 400

    try:

        from feedback_storage import save_feedback

        save_feedback(

            image_path=last["image_path"],

            predicted_label=predicted_label,

            corrected_label=corrected_label,

            feedback_type=feedback_type,

            stage1_prediction=last.get("stage1_prediction"),

            stage2_prediction=last.get("stage2_prediction"),

            final_status=last.get("status"),

            model_version="v1"

        )

        return jsonify({

            "success": True,

            "message": (
                "Thank you! Your feedback has been recorded for verification."
            )

        })

    except Exception as error:

        app.logger.exception("Feedback saving failed")

        return jsonify({
            "error": str(error)
        }), 500


# ==========================================
# SAVE FARMER LOCATION
# ==========================================

@app.route("/set-location", methods=["POST"])
def set_location():

    data = request.get_json(silent=True) or {}

    try:

        latitude = float(data.get("latitude"))

        longitude = float(data.get("longitude"))

        if not (
            -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):

            raise ValueError("Invalid coordinates")

    except (TypeError, ValueError):

        return jsonify({

            "success": False,

            "error": "Please select a valid location."

        }), 400

    address = str(
        data.get("address") or "Selected location"
    )[:500]

    session["farm_location"] = {

        "latitude": latitude,

        "longitude": longitude,

        "address": address

    }

    # Clear old conversation when location changes.
    session.pop("cottonsense_chat_history", None)

    return jsonify({

        "success": True,

        "message": "Location saved successfully."

    })


# ==========================================
# COTTONSENSE AI CHATBOT
# ==========================================

@app.route("/chat", methods=["POST"])
def cottonsense_chat():

    data = request.get_json(silent=True) or {}

    message = str(
        data.get("message") or ""
    ).strip()

    if not message:

        return jsonify({

            "error": "Please type your question."

        }), 400

    if len(message) > 1500:

        return jsonify({

            "error": "Please keep your question under 1500 characters."

        }), 400

    # --------------------------------------
    # GET LATEST DISEASE PREDICTION
    # --------------------------------------

    last_prediction = session.get(
        "last_prediction"
    ) or {}

    disease = last_prediction.get(
        "prediction"
    )

    # --------------------------------------
    # GET CONFIRMED FARMER LOCATION
    # --------------------------------------

    location = session.get(
        "farm_location"
    ) or {}

    # --------------------------------------
    # GET CONVERSATION HISTORY
    # --------------------------------------

    history = session.get(
        "cottonsense_chat_history",
        []
    )

    try:

        from chatbot_integrated import build_context, ask_gemini

        # Build disease, location and weather context.
        context = build_context(

            prediction=disease,

            address=location.get("address", ""),

            latitude=location.get("latitude"),

            longitude=location.get("longitude"),

            question=message

        )
        # Generate AI response.
        answer = ask_gemini(

            message,

            history[-16:],

            context

        )

        if not isinstance(answer, str) or not answer.strip():

            raise RuntimeError(
                "The chatbot returned an empty response."
            )

        # ----------------------------------
        # SAVE CONVERSATION HISTORY
        # ----------------------------------

        history.extend([

            {
                "role": "user",
                "text": message
            },

            {
                "role": "assistant",
                "text": answer
            }

        ])

        session["cottonsense_chat_history"] = history[-16:]

        return jsonify({

            "success": True,

            "answer": answer,

            "context": {

                "disease": disease or "Not available",

                "location": location.get(
                    "address",
                    "Not selected"
                )

            }

        })

    except Exception:

        app.logger.exception(
            "CottonSense chatbot error"
        )

        return jsonify({

            "error": (
                "The AI assistant is temporarily unavailable. "
                "Please check your Gemini API configuration "
                "and internet connection."
            )

        }), 500


# ==========================================
# RESET CHAT CONVERSATION
# ==========================================

@app.route("/chat/reset", methods=["POST"])
def reset_cottonsense_chat():

    session.pop("cottonsense_chat_history", None)

    return jsonify({

        "success": True,

        "message": "Conversation cleared."

    })


# ==========================================
# ADMIN LOGIN
# ==========================================

@app.route("/admin", methods=["GET", "POST"])
def admin_login():

    if request.method == "POST":

        password = request.form.get("password", "")

        if password == ADMIN_PASSWORD:

            session["admin_logged_in"] = True

            return redirect(
                url_for("admin_dashboard")
            )

        flash("Incorrect password.", "error")

    return render_template(
        "admin.html",
        logged_in=False
    )


# ==========================================
# ADMIN DASHBOARD
# ==========================================

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():

    try:

        from feedback_storage import (
            get_feedback_summary,
            read_feedback_records
        )

        summary = get_feedback_summary()

        records = read_feedback_records()

        if hasattr(records, "to_dict"):

            records = records.to_dict(
                orient="records"
            )

    except Exception as error:

        app.logger.exception(
            "Could not load feedback records"
        )

        summary = {}

        records = []

        flash(
            f"Could not load feedback records: {error}",
            "error"
        )

    return render_template(

        "admin.html",

        logged_in=True,

        summary=summary,

        records=records

    )


# ==========================================
# ADMIN INCREMENTAL TRAINING
# ==========================================

@app.route("/admin/train", methods=["POST"])
@admin_required
def admin_train():

    script = BASE_DIR / "incremental_training.py"

    if not script.exists():

        flash(
            "incremental_training.py was not found.",
            "error"
        )

        return redirect(
            url_for("admin_dashboard")
        )

    try:

        result = subprocess.run(

            [sys.executable, str(script)],

            cwd=str(BASE_DIR),

            capture_output=True,

            text=True,

            timeout=3600

        )

        if result.returncode == 0:

            flash(
                "Incremental training completed. Review validation metrics before using the new checkpoint.",
                "success"
            )

        else:

            flash(
                "Training failed. Check the terminal output for details.",
                "error"
            )

        session["training_output"] = (

            result.stdout[-10000:]
            + "\n"
            + result.stderr[-5000:]

        )

    except subprocess.TimeoutExpired:

        flash(
            "Training exceeded the one-hour limit.",
            "error"
        )

    except Exception as error:

        flash(
            f"Training error: {error}",
            "error"
        )

    return redirect(
        url_for("admin_dashboard")
    )


# ==========================================
# ADMIN LOGOUT
# ==========================================

@app.route("/admin/logout")
def admin_logout():

    session.pop("admin_logged_in", None)

    return redirect(
        url_for("home")
    )


# ==========================================
# COMMON TEMPLATE DATA
# ==========================================

@app.context_processor
def inject_common_data():

    return {

        "class_names": CLASS_NAMES

    }


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="127.0.0.1",

        port=5000

    )