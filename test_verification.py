from feedback_manager import (
    verify_feedback,
    show_feedback_summary
)

record_id = "5ac95805-b79e-4b14-b4b2-589ded37b272"

try:

    verify_feedback(
        record_id=record_id,
        verified_class="Target spot",
        verifier="project_reviewer"
    )

except Exception as error:

    print("\nExpected verification restriction:")
    print(error)

show_feedback_summary()