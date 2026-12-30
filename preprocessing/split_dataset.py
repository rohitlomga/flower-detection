
from pathlib import Path
import shutil
from collections import Counter

from PIL import Image
from sklearn.model_selection import train_test_split


# STEP 1: Define paths

BASE_DIR = Path(__file__).resolve().parents[1]

# Original complete dataset
SOURCE_PATH = BASE_DIR / "dataset" / "Training Data"

# New output directory
OUTPUT_PATH = BASE_DIR / "dataset" / "Flower-Classification-Split"


# STEP 2: Define image extensions

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# STEP 3: Validate source and output paths

if not SOURCE_PATH.is_dir():
    raise FileNotFoundError(
        f"Original dataset not found: {SOURCE_PATH}"
    )

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}. "
        "Inspect it before running the script again."
    )


# STEP 4: Collect valid image paths and labels

image_paths = []
labels = []

categories = sorted(
    folder for folder in SOURCE_PATH.iterdir()
    if folder.is_dir()
)

if not categories:
    raise ValueError("No flower category folders found!")


for category_folder in categories:

    category = category_folder.name

    for image_path in category_folder.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()

            image_paths.append(image_path)
            labels.append(category)

        except Exception:
            print("Skipping corrupted image:", image_path)


# STEP 5: Display dataset information

class_counts = Counter(labels)

print("\nORIGINAL DATASET SUMMARY")
print("Total valid images:", len(image_paths))
print("Total categories:", len(class_counts))

for category, count in sorted(class_counts.items()):
    print(f"{category}: {count}")

if not class_counts:
    raise ValueError("No valid images found!")

# Ensure enough images for stratified 70:15:15 splitting
if min(class_counts.values()) < 7:
    raise ValueError(
        "Each category needs at least 7 valid images "
        "for this stratified split."
    )


# STEP 6: Split training and temporary datasets

X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)


# STEP 7: Split temporary dataset into validation and testing

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# STEP 8: Organize splits

splits = {
    "Training Data": (X_train, y_train),
    "Validation Data": (X_val, y_val),
    "Testing Data": (X_test, y_test)
}


# STEP 9: Copy images into output directories

for split_name, (paths, split_labels) in splits.items():

    for image_path, category in zip(paths, split_labels):

        destination_folder = (
            OUTPUT_PATH / split_name / category
        )

        destination_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        # Preserve nested paths within each category
        relative_path = image_path.relative_to(
            SOURCE_PATH / category
        )

        destination = destination_folder / relative_path

        shutil.copy2(image_path, destination)


# STEP 10: Print final summary

print("\nDATASET SPLITTING COMPLETED")

for split_name, (paths, split_labels) in splits.items():

    print(f"\n{split_name}")
    print("Total images:", len(paths))

    split_counts = Counter(split_labels)

    for category, count in sorted(split_counts.items()):
        print(f"{category}: {count}")


print("\nOriginal dataset:", SOURCE_PATH)
print("New dataset location:", OUTPUT_PATH)
print("\nOriginal images have not been modified.")
