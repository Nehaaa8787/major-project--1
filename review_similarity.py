
import pandas as pd

FILE = "outputs/cleaned_similar_image_candidates.csv"

df = pd.read_csv(FILE)

same_class = df[df["class_1"] == df["class_2"]]
cross_class = df[df["class_1"] != df["class_2"]]

print("\nCLEANED DATASET SIMILARITY REPORT")
print("===================================")

print("Total similar pairs:", len(df))
print("Same-class pairs:", len(same_class))
print("Cross-class pairs:", len(cross_class))

print("\nDistance distribution:")
print(df["distance"].value_counts().sort_index())

# Save cross-class candidates separately
cross_class.to_csv(
    "outputs/cleaned_cross_class_candidates.csv",
    index=False
)

print("\nCross-class candidates saved to:")
print("outputs/cleaned_cross_class_candidates.csv")

print("\nFirst 20 cross-class candidates:")

if len(cross_class) > 0:
    print(cross_class.head(20).to_string(index=False))
else:
    print("No cross-class candidates found.")

print("\nANALYSIS COMPLETED!")
