
from pathlib import Path
from collections import defaultdict
from PIL import Image
import pandas as pd
import hashlib


# ==========================================================
# STEP 1: DEFINE DATASET PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "Flower-Classification-Clean-Split"
)

SPLITS = [
    "Training Data",
    "Validation Data",
    "Testing Data"
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

# Images smaller than this threshold will be flagged.
MIN_WIDTH = 100
MIN_HEIGHT = 100

OUTPUT_DIR = BASE_DIR / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 60)
print("FLOWER DATASET QUALITY ANALYSIS")
print("=" * 60)

print("Dataset path:", DATASET_PATH)
print("Dataset exists:", DATASET_PATH.exists())


# ==========================================================
# STEP 2: CALCULATE IMAGE HASH
# ==========================================================

def calculate_image_hash(image_path):

    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(8192),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ==========================================================
# STEP 3: ANALYZE ALL IMAGES
# ==========================================================

def analyze_dataset():

    image_records = []

    category_records = []

    hash_groups = defaultdict(list)

    total_images = 0
    total_valid = 0
    total_corrupted = 0
    total_small = 0

    for split in SPLITS:

        split_path = DATASET_PATH / split

        print("\n" + "=" * 60)
        print("ANALYZING:", split)
        print("=" * 60)

        if not split_path.exists():

            print("Missing folder:", split_path)

            continue

        categories = sorted(

            folder

            for folder in split_path.iterdir()

            if folder.is_dir()

        )

        split_total = 0
        split_valid = 0
        split_corrupted = 0

        for category_folder in categories:

            category = category_folder.name

            image_files = sorted(

                path

                for path in category_folder.iterdir()

                if path.is_file()

                and path.suffix.lower() in IMAGE_EXTENSIONS

            )

            category_valid = 0
            category_corrupted = 0

            print("\nCategory:", category)

            for image_path in image_files:

                total_images += 1
                split_total += 1

                image_hash = None
                width = None
                height = None

                status = "Valid"
                small_image = False

                try:

                    # First verify image integrity.
                    with Image.open(image_path) as img:

                        img.verify()

                    # Reopen after verify to read dimensions.
                    with Image.open(image_path) as img:

                        width, height = img.size

                        img.load()

                    # Calculate exact file hash.
                    image_hash = calculate_image_hash(
                        image_path
                    )

                    category_valid += 1
                    split_valid += 1
                    total_valid += 1

                    if (
                        width < MIN_WIDTH
                        or height < MIN_HEIGHT
                    ):

                        small_image = True
                        total_small += 1

                        print(
                            "SMALL IMAGE:",
                            image_path.name,
                            width,
                            "x",
                            height
                        )

                    hash_groups[image_hash].append({

                        "Split": split,

                        "Category": category,

                        "File Path": str(image_path)

                    })

                except Exception as e:

                    status = "Corrupted"

                    category_corrupted += 1
                    split_corrupted += 1
                    total_corrupted += 1

                    print(
                        "CORRUPTED:",
                        image_path,
                        "| Error:",
                        str(e)
                    )

                image_records.append({

                    "Split": split,

                    "Category": category,

                    "File Name": image_path.name,

                    "File Path": str(image_path),

                    "Width": width,

                    "Height": height,

                    "Status": status,

                    "Small Image": small_image,

                    "SHA256": image_hash

                })

            category_records.append({

                "Split": split,

                "Category": category,

                "Total Images": len(image_files),

                "Valid Images": category_valid,

                "Corrupted Images": category_corrupted

            })

            print(
                f"Total: {len(image_files)} | "
                f"Valid: {category_valid} | "
                f"Corrupted: {category_corrupted}"
            )

        print("\nSplit summary:")

        print("Total images:", split_total)

        print("Valid images:", split_valid)

        print("Corrupted images:", split_corrupted)

    return (
        image_records,
        category_records,
        hash_groups,
        total_images,
        total_valid,
        total_corrupted,
        total_small
    )


# ==========================================================
# STEP 4: DETECT DUPLICATE IMAGES
# ==========================================================

def analyze_duplicates(hash_groups):

    duplicate_records = []

    duplicate_group_count = 0

    duplicate_extra_images = 0

    cross_split_groups = 0

    cross_category_groups = 0

    for image_hash, files in hash_groups.items():

        if len(files) <= 1:

            continue

        duplicate_group_count += 1

        duplicate_extra_images += len(files) - 1

        splits = set(
            item["Split"]
            for item in files
        )

        categories = set(
            item["Category"]
            for item in files
        )

        cross_split = len(splits) > 1

        cross_category = len(categories) > 1

        if cross_split:

            cross_split_groups += 1

        if cross_category:

            cross_category_groups += 1

        for item in files:

            duplicate_records.append({

                "SHA256": image_hash,

                "Split": item["Split"],

                "Category": item["Category"],

                "File Path": item["File Path"],

                "Duplicate Count": len(files),

                "Cross Split Duplicate": cross_split,

                "Cross Category Duplicate": cross_category

            })

    print("\n" + "=" * 60)

    print("DUPLICATE ANALYSIS")

    print("=" * 60)

    print("Duplicate groups:", duplicate_group_count)

    print("Extra duplicate images:", duplicate_extra_images)

    print("Cross-split duplicate groups:", cross_split_groups)

    print("Cross-category duplicate groups:", cross_category_groups)

    return (
        duplicate_records,
        duplicate_group_count,
        duplicate_extra_images,
        cross_split_groups,
        cross_category_groups
    )


# ==========================================================
# STEP 5: GENERATE REPORTS
# ==========================================================

if __name__ == "__main__":

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    (
        image_records,
        category_records,
        hash_groups,
        total_images,
        total_valid,
        total_corrupted,
        total_small
    ) = analyze_dataset()

    # Convert records into DataFrames.

    image_df = pd.DataFrame(image_records)

    category_df = pd.DataFrame(category_records)

    # Duplicate analysis.

    (
        duplicate_records,
        duplicate_group_count,
        duplicate_extra_images,
        cross_split_groups,
        cross_category_groups
    ) = analyze_duplicates(hash_groups)

    duplicate_df = pd.DataFrame(duplicate_records)

    # ======================================================
    # STEP 6: SAVE CSV REPORTS
    # ======================================================

    # Individual image analysis.

    image_report = OUTPUT_DIR / "image_quality_report.csv"

    image_df.to_csv(
        image_report,
        index=False
    )

    # Category-wise analysis.

    category_report = OUTPUT_DIR / "dataset_analysis.csv"

    category_df.to_csv(
        category_report,
        index=False
    )

    # Duplicate image report.

    duplicate_report = OUTPUT_DIR / "duplicate_images.csv"

    duplicate_df.to_csv(
        duplicate_report,
        index=False
    )

    # ======================================================
    # STEP 7: GENERATE SUMMARY
    # ======================================================

    unique_images = len(hash_groups)

    summary = {

        "Total Images": total_images,

        "Valid Images": total_valid,

        "Corrupted Images": total_corrupted,

        "Small Images": total_small,

        "Unique Image Hashes": unique_images,

        "Duplicate Groups": duplicate_group_count,

        "Extra Duplicate Images": duplicate_extra_images,

        "Cross Split Duplicate Groups": cross_split_groups,

        "Cross Category Duplicate Groups": cross_category_groups

    }

    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["Metric", "Value"]
    )

    summary_report = OUTPUT_DIR / "dataset_quality_summary.csv"

    summary_df.to_csv(
        summary_report,
        index=False
    )

    # ======================================================
    # STEP 8: PRINT FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 60)

    print("FINAL DATASET QUALITY SUMMARY")

    print("=" * 60)

    for metric, value in summary.items():

        print(f"{metric}: {value}")

    print("\nReports saved successfully!")

    print("\n1. Image quality:", image_report)

    print("2. Category analysis:", category_report)

    print("3. Duplicate images:", duplicate_report)

    print("4. Quality summary:", summary_report)

    print("\n" + "=" * 60)

    print("DATASET ANALYSIS COMPLETED")

    print("=" * 60)
