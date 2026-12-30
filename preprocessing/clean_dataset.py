
import os
import hashlib
import pandas as pd

from pathlib import Path
from PIL import Image


# STEP 1: Dataset paths

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "Flower-Classification-Split"
)

SPLITS = [
    "Training Data",
    "Validation Data",
    "Testing Data"
]


# STEP 2: Supported image extensions

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# STEP 3: Calculate image hash

def calculate_image_hash(image_path):

    hasher = hashlib.md5()

    with open(image_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(4096),
            b""
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


# STEP 4: Verify individual images

def check_image(image_path):

    result = {
        "Image": str(image_path),
        "Category": image_path.parent.name,
        "Extension": image_path.suffix.lower(),
        "Width": None,
        "Height": None,
        "Status": "Valid",
        "Hash": None
    }

    try:

        with Image.open(image_path) as img:

            result["Width"] = img.width
            result["Height"] = img.height

            img.verify()

        # Generate image hash
        result["Hash"] = calculate_image_hash(
            image_path
        )

        # Check image dimensions
        if result["Width"] < 100 or result["Height"] < 100:

            result["Status"] = "Very Small Image"

    except Exception:

        result["Status"] = "Corrupted Image"

    return result


# STEP 5: Scan dataset

def scan_dataset():

    results = []

    for split in SPLITS:

        split_path = DATASET_PATH / split

        print(f"\nScanning: {split}")

        if not split_path.exists():

            print("Split folder not found!")

            continue

        for category_path in split_path.iterdir():

            if not category_path.is_dir():

                continue

            for image_path in category_path.iterdir():

                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:

                    continue

                result = check_image(image_path)

                result["Split"] = split

                results.append(result)

    return results


# STEP 6: Detect exact duplicate images


def detect_duplicates(results):

    hash_groups = {}

    for result in results:

        image_hash = result["Hash"]

        if image_hash is None:
            continue

        if image_hash not in hash_groups:

            hash_groups[image_hash] = []

        hash_groups[image_hash].append({

            "Image": result["Image"],

            "Split": result["Split"],

            "Category": result["Category"]

        })

    # Keep only groups containing duplicates

    duplicate_groups = {

        image_hash: records

        for image_hash, records in hash_groups.items()

        if len(records) > 1

    }

    return duplicate_groups


    hash_groups = {}

    for result in results:

        image_hash = result["Hash"]

        if image_hash is None:

            continue

        if image_hash not in hash_groups:

            hash_groups[image_hash] = []

        hash_groups[image_hash].append(
            result["Image"]
        )

    duplicate_groups = {
        image_hash: paths
        for image_hash, paths in hash_groups.items()
        if len(paths) > 1
    }

    return duplicate_groups


# STEP 7: Generate quality report

def generate_report():

    print("\nStarting dataset quality analysis...")

    results = scan_dataset()

    df = pd.DataFrame(results)

    duplicates = detect_duplicates(results)

    # Identify images that need attention
    print("\nDATASET QUALITY REPORT")

    print("------------------------------")

    print("Total images:", len(df))

    print(
        "Valid images:",
        len(df[df["Status"] == "Valid"])
    )

    print(
        "Very small images:",
        len(df[df["Status"] == "Very Small Image"])
    )

    print(
        "Corrupted images:",
        len(df[df["Status"] == "Corrupted Image"])
    )

    print(
        "Duplicate image groups:",
        len(duplicates)
    )

    # Save complete report
    OUTPUT_DIR = BASE_DIR / "evaluation"

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH = (
        OUTPUT_DIR / "dataset_quality_report.csv"
    )

    df.to_csv(
        REPORT_PATH,
        index=False
    )


# Save duplicate report separately

    duplicate_rows = []

    for image_hash, records in duplicates.items():

        for record in records:

            duplicate_rows.append({

                "Hash": image_hash,

                "Image": record["Image"],

                "Split": record["Split"],

                "Category": record["Category"]

            })


    duplicate_df = pd.DataFrame(duplicate_rows)

    duplicate_df.to_csv(

        OUTPUT_DIR / "duplicate_images.csv",

        index=False

    )


    print("\nQuality report saved at:")
    print(REPORT_PATH)

    print("\nDuplicate report saved at:")
    print(OUTPUT_DIR / "duplicate_images.csv")


# STEP 8: Execute

if __name__ == "__main__":

    generate_report()





# STEP 6: Detect exact duplicate images

def detect_duplicates(results):

    hash_groups = {}

    for result in results:

        image_hash = result["Hash"]

        if image_hash is None:
            continue

        if image_hash not in hash_groups:
            hash_groups[image_hash] = []

        hash_groups[image_hash].append({

            "Image": result["Image"],
            "Split": result["Split"],
            "Category": result["Category"]

        })

    # Keep only duplicate groups

    duplicate_groups = {

        image_hash: records

        for image_hash, records in hash_groups.items()

        if len(records) > 1

    }

    return duplicate_groups


# STEP 7: Generate dataset quality report

def generate_report():

    print("\nStarting dataset quality analysis...")

    results = scan_dataset()

    df = pd.DataFrame(results)

    duplicates = detect_duplicates(results)

    print("\nDATASET QUALITY REPORT")
    print("------------------------------")

    print("Total images:", len(df))

    print(
        "Valid images:",
        len(df[df["Status"] == "Valid"])
    )

    print(
        "Very small images:",
        len(df[df["Status"] == "Very Small Image"])
    )

    print(
        "Corrupted images:",
        len(df[df["Status"] == "Corrupted Image"])
    )

    print(
        "Duplicate image groups:",
        len(duplicates)
    )

    # Create evaluation folder

    OUTPUT_DIR = BASE_DIR / "evaluation"

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save quality report

    REPORT_PATH = OUTPUT_DIR / "dataset_quality_report.csv"

    df.to_csv(
        REPORT_PATH,
        index=False
    )

    # Save duplicate report

    duplicate_rows = []

    for image_hash, records in duplicates.items():

        for record in records:

            duplicate_rows.append({

                "Hash": image_hash,
                "Image": record["Image"],
                "Split": record["Split"],
                "Category": record["Category"]

            })

    duplicate_df = pd.DataFrame(

        duplicate_rows,

        columns=[
            "Hash",
            "Image",
            "Split",
            "Category"
        ]

    )

    duplicate_path = OUTPUT_DIR / "duplicate_images.csv"

    duplicate_df.to_csv(
        duplicate_path,
        index=False
    )

    print("\nQuality report saved at:")
    print(REPORT_PATH)

    print("\nDuplicate report saved at:")
    print(duplicate_path)


# STEP 8: Analyze duplicate images across splits

def analyze_duplicate_splits():

    duplicate_path = (
        BASE_DIR
        / "evaluation"
        / "duplicate_images.csv"
    )

    df = pd.read_csv(duplicate_path)

    print("\nDUPLICATE IMAGE ANALYSIS")
    print("------------------------------")

    print("Columns:", df.columns.tolist())

    print("\nFirst 10 duplicate records:")

    print(df.head(10).to_string(index=False))

    # Check split information

    if "Split" not in df.columns:

        print("Split column not found!")

        return

    # Count unique splits for each hash

    split_counts = (
        df.groupby("Hash")["Split"].nunique()
    )

    cross_split = split_counts[split_counts > 1]

    same_split = split_counts[split_counts == 1]

    print(
        "\nDuplicate groups across different splits:",
        len(cross_split)
    )

    print(
        "\nDuplicate groups within the same split only:",
        len(same_split)
    )

    print(
        "\nTotal duplicate groups:",
        len(split_counts)
    )


# STEP 9: Execute

if __name__ == "__main__":

    generate_report()

    analyze_duplicate_splits()
