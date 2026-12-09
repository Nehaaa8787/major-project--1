from feedback_manager import (
    record_feedback,
    show_feedback_summary
)

record_id = record_feedback(
    image_path=r"D:\Current\t2.jpg",
    predicted_class="bacterial_blight",
    confidence=0.7020,
    user_correct=True,
    corrected_class=None,
    source="internet_image"
)

print("\nFeedback Record ID:", record_id)

show_feedback_summary()