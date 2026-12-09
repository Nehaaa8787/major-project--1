from feedback_storage import (
    save_feedback,
    CLASS_NAMES
)


def collect_feedback(
    image_path,
    predicted_label,
    model_version="v1",
    stage1_prediction="unknown",
    stage2_prediction="unknown",
    final_status="unknown"
):

    print("\n==========================================")
    print("             USER FEEDBACK")
    print("==========================================")

    print("Predicted disease:", predicted_label)

    if final_status == "Uncertain":

        print("\nWARNING: Model disagreement detected.")

        print("Stage 1:", stage1_prediction)
        print("Stage 2:", stage2_prediction)

        print(
            "Please inspect the image carefully."
        )

    print("\nIs this prediction correct?")

    print("1. Yes")
    print("2. No")

    while True:

        choice = input(
            "\nEnter your choice (1/2): "
        ).strip()

        if choice in ["1", "2"]:
            break

        print("Invalid choice. Enter 1 or 2.")

    # =============================================
    # USER CONFIRMS PREDICTION
    # =============================================

    if choice == "1":

        corrected_label = predicted_label

        feedback_type = "confirmed"

        print("\nPrediction confirmed.")

    # =============================================
    # USER CORRECTS PREDICTION
    # =============================================

    else:

        print("\nSelect the correct disease:")

        for index, class_name in enumerate(CLASS_NAMES):

            print(f"{index}. {class_name}")

        while True:

            try:

                correct_choice = int(
                    input(
                        "\nEnter the correct class number: "
                    )
                )

                if 0 <= correct_choice < len(CLASS_NAMES):

                    corrected_label = CLASS_NAMES[
                        correct_choice
                    ]

                    break

                print("Enter a number between 0 and 6.")

            except ValueError:

                print("Invalid input.")

        feedback_type = "corrected"

        print(
            "\nCorrected label:",
            corrected_label
        )

    # =============================================
    # COMMON STORAGE PROCESS
    # =============================================

    print("\nChecking duplicate status...")

    result = save_feedback(

        image_path=image_path,

        predicted_label=predicted_label,

        corrected_label=corrected_label,

        feedback_type=feedback_type,

        stage1_prediction=stage1_prediction,

        stage2_prediction=stage2_prediction,

        final_status=final_status,

        model_version=model_version
    )

    print("\n========== FEEDBACK RESULT ==========")

    if result["conflict"]:

        print(
            "Conflicting feedback recorded for manual review."
        )

    elif result["duplicate"]:

        print(
            "Duplicate image detected. "
            "Feedback submission was still recorded."
        )

    else:

        print("New feedback successfully submitted.")

    print(
        "Verification status:",
        result["verification_status"]
    )

    return result