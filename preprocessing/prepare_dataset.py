
import hashlib
import random
import shutil
import csv

from pathlib import Path
from PIL import Image


# STEP 1: Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

SOURCE_DIR = BASE_DIR / "dataset" / "Training Data"

OUTPUT_DIR = (
    BASE_DIR
    / "dataset"
    / "Flower-Classification-Clean-Split"
)

REPORT_DIR = BASE_DIR / "evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# STEP 2: Configuration

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

IMAGE_SIZE = 100

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# STEP 3: Calculate MD5 hash

def calculate_hash(image_path):

    hasher = hashlib.md5()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4096),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


# STEP 4: Validate images

def validate_image(image_path):

    try:

        with Image.open(image_path) as img:

            width, height = img.size

            img.verify()

        if width < IMAGE_SIZE or height < IMAGE_SIZE:

            return False, "Very Small Image"

        return True, "Valid"

    except Exception:

        return False, "Corrupted Image"


# STEP 5: Scan original dataset

def scan_dataset():

    print("\nSTEP 1: SCANNING ORIGINAL DATASET")

    if not SOURCE_DIR.exists():

        raise FileNotFoundError(
            f"Original dataset not found: {SOURCE_DIR}"
        )

    image_records = []

    quality_records = []

    class_folders = sorted(
        folder
        for folder in SOURCE_DIR.iterdir()
        if folder.is_dir()
    )

    if not class_folders:

        raise ValueError("No flower category folders found.")

    for class_folder in class_folders:

        category = class_folder.name

        print(f"Scanning: {category}")

        for image_path in class_folder.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            valid, status = validate_image(image_path)

            quality_records.append({

                "Image": str(image_path),
                "Category": category,
                "Status": status

            })

            if not valid:
                continue

            image_records.append({

                "Image": image_path,
                "Category": category,
                "Hash": calculate_hash(image_path)

            })

    print("Images scanned:", len(quality_records))
    print("Valid images:", len(image_records))

    return image_records, quality_records


# STEP 6: Remove duplicate images

def remove_duplicates(image_records):

    print("\nSTEP 2: REMOVING DUPLICATES")

    hash_groups = {}

    for record in image_records:

        image_hash = record["Hash"]

        hash_groups.setdefault(
            image_hash, []
        ).append(record)

    unique_images = []

    duplicate_records = []

    cross_class_conflicts = []

    for image_hash, records in hash_groups.items():

        categories = {
            record["Category"]
            for record in records
        }

        # Same image found under different labels.
        # Exclude these images for manual review.

        if len(categories) > 1:

            for record in records:

                cross_class_conflicts.append({

                    "Hash": image_hash,
                    "Image": str(record["Image"]),
                    "Category": record["Category"]

                })

            continue

        # Keep only one copy from the same category.

        unique_images.append(records[0])

        for duplicate in records[1:]:

            duplicate_records.append({

                "Hash": image_hash,
                "Image": str(duplicate["Image"]),
                "Category": duplicate["Category"],
                "Kept Image": str(records[0]["Image"])

            })

    print("Unique images:", len(unique_images))

    print(
        "Same-class duplicate copies removed:",
        len(duplicate_records)
    )

    print(
        "Cross-class conflicting images:",
        len(cross_class_conflicts)
    )

    return (
        unique_images,
        duplicate_records,
        cross_class_conflicts
    )


# STEP 7: Split dataset by category

def split_dataset(unique_images):

    print("\nSTEP 3: SPLITTING DATASET")

    random.seed(SEED)

    splits = {

        "Training Data": [],
        "Validation Data": [],
        "Testing Data": []

    }

    categories = sorted({

        record["Category"]
        for record in unique_images

    })

    for category in categories:

        category_images = [

            record
            for record in unique_images
            if record["Category"] == category

        ]

        random.shuffle(category_images)

        total = len(category_images)

        train_count = int(total * TRAIN_RATIO)

        val_count = int(total * VAL_RATIO)

        training = category_images[:train_count]

        validation = category_images[
            train_count:train_count + val_count
        ]

        testing = category_images[
            train_count + val_count:
        ]

        splits["Training Data"].extend(training)

        splits["Validation Data"].extend(validation)

        splits["Testing Data"].extend(testing)

        print(
            f"{category}: "
            f"Training={len(training)}, "
            f"Validation={len(validation)}, "
            f"Testing={len(testing)}"
        )

    return splits


# STEP 8: Copy images into new folders

def save_dataset(splits):

    print("\nSTEP 4: SAVING CLEAN DATASET")

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):

        raise FileExistsError(
            f"Output folder already contains files: {OUTPUT_DIR}. "
            "Rename or move it before running again."
        )

    for split_name, records in splits.items():

        for record in records:

            category = record["Category"]

            destination_folder = (
                OUTPUT_DIR
                / split_name
                / category
            )

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            source = record["Image"]

            destination = (
                destination_folder / source.name
            )

            shutil.copy2(source, destination)

    print("Clean dataset saved at:")
    print(OUTPUT_DIR)


# STEP 9: Save cleaning reports

def save_reports(
    quality_records,
    duplicate_records,
    conflict_records,
    splits
):

    print("\nSTEP 5: SAVING REPORTS")

    reports = {

        "dataset_cleaning_report.csv": quality_records,

        "removed_duplicates.csv": duplicate_records,

        "cross_class_conflicts.csv": conflict_records

    }

    for filename, records in reports.items():

        path = REPORT_DIR / filename

        columns = (
            list(records[0].keys())
            if records
            else (
                ["Image", "Category", "Status"]
                if filename == "dataset_cleaning_report.csv"
                else (
                    ["Hash", "Image", "Category", "Kept Image"]
                    if filename == "removed_duplicates.csv"
                    else ["Hash", "Image", "Category"]
                )
            )
        )

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()
            writer.writerows(records)

        print("Saved:", path)

    # Save split summary

    summary_path = REPORT_DIR / "clean_split_summary.csv"

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Split",
            "Total Images"
        ])

        for split_name, records in splits.items():

            writer.writerow([
                split_name,
                len(records)
            ])

    print("Saved:", summary_path)


# STEP 10: Execute pipeline

if __name__ == "__main__":

    print("=" * 50)
    print("FLOWER DATASET CLEANING PIPELINE")
    print("=" * 50)

    images, quality = scan_dataset()

    unique, duplicates, conflicts = remove_duplicates(
        images
    )

    if not unique:

        raise ValueError("No usable images available.")

    splits = split_dataset(unique)

    save_dataset(splits)

    save_reports(
        quality,
        duplicates,
        conflicts,
        splits
    )

    print("\nDATASET CLEANING COMPLETED!")

    print(
        "Total unique images:",
        len(unique)
    )

    print(
        "Total removed duplicate copies:",
        len(duplicates)
    )

    print(
        "Cross-class conflicts requiring review:",
        len(conflicts)
    )
