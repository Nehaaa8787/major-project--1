from feedback_manager import (
    record_feedback,
    show_feedback_summary
)

record_id = record_feedback(
    image_path=r"D:\Current\t1.jpg",
    predicted_class="fussarium_wilt",
    confidence=0.7849,
    user_correct=False,
    corrected_class="Target spot",
    source="internet_image"
)

print("\nFeedback Record ID:", record_id)

show_feedback_summary()