
from pathlib import Path
from collections import Counter
from PIL import Image, ImageFilter, ImageStat, ImageOps, ImageDraw
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math


# ==========================================
# STEP 1: PROJECT CONFIGURATION
# ==========================================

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

OUTPUT_DIR = (
    BASE_DIR
    / "evaluation"
    / "image_quality_review"
)

CONTACT_SHEET_DIR = (
    OUTPUT_DIR
    / "contact_sheets"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONTACT_SHEET_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# STEP 2: QUALITY THRESHOLDS
# ==========================================

MIN_WIDTH = 128
MIN_HEIGHT = 128

MIN_FILE_SIZE_KB = 10

MIN_BLUR_SCORE = 80

MAX_ASPECT_RATIO = 3.0

RESIZE_SIZE = (256, 256)

# Contact sheet configuration

THUMBNAIL_SIZE = (280, 200)

COLUMNS = 4
ROWS = 5

IMAGES_PER_SHEET = COLUMNS * ROWS

CARD_WIDTH = 320
CARD_HEIGHT = 290

HEADER_HEIGHT = 50


# ==========================================
# STEP 3: CALCULATE BLUR SCORE
# ==========================================

def calculate_blur_score(image):

    """
    Calculate variance of Laplacian.

    Lower score:
        Potentially blurry image.

    Higher score:
        Potentially sharper image.

    Note:
        This is a heuristic, not a definitive
        measure of image quality.
    """

    gray = image.convert("L")

    gray = gray.resize(RESIZE_SIZE)

    pixels = np.asarray(
        gray,
        dtype=np.float32
    )

    padded = np.pad(
        pixels,
        1,
        mode="edge"
    )

    laplacian = (
        padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        - 4 * pixels
    )

    return float(np.var(laplacian))


# ==========================================
# STEP 4: INSPECT INDIVIDUAL IMAGE
# ==========================================

def inspect_image(image_path, split, category):

    issues = []

    file_size_kb = None

    try:

        file_size_kb = (
            image_path.stat().st_size / 1024
        )

        # First verify image integrity

        with Image.open(image_path) as img:

            img.verify()

        # Reopen image after verification

        with Image.open(image_path) as img:

            img = ImageOps.exif_transpose(img)

            width, height = img.size

            image = img.convert("RGB")

            # Check dimensions

            if (
                width < MIN_WIDTH
                or height < MIN_HEIGHT
            ):

                issues.append("Small Image")

            # Check file size

            # if file_size_kb < MIN_FILE_SIZE_KB:

            #     issues.append("Small File Size")

            # Check aspect ratio

            aspect_ratio = width / height

            if (
                aspect_ratio > MAX_ASPECT_RATIO
                or aspect_ratio < 1 / MAX_ASPECT_RATIO
            ):

                issues.append("Unusual Aspect Ratio")

            # Check blur

            blur_score = calculate_blur_score(
                image
            )

            if blur_score < MIN_BLUR_SCORE:

                issues.append("Potentially Blurry")

            # Final result

            return {

                "Split": split,

                "Category": category,

                "Image": image_path.name,

                "Image Path": str(image_path),

                "Width": width,

                "Height": height,

                "File Size KB": round(
                    file_size_kb, 2
                ),

                "Aspect Ratio": round(
                    aspect_ratio, 2
                ),

                "Blur Score": round(
                    blur_score, 2
                ),

                "Status": (
                    "Suspicious"
                    if issues
                    else "Good"
                ),

                "Issues": ", ".join(issues)

            }

    except Exception as e:

        return {

            "Split": split,

            "Category": category,

            "Image": image_path.name,

            "Image Path": str(image_path),

            "Width": None,

            "Height": None,

            "File Size KB": (
                round(file_size_kb, 2)
                if file_size_kb is not None
                else None
            ),

            "Aspect Ratio": None,

            "Blur Score": None,

            "Status": "Corrupted",

            "Issues": str(e)

        }


# ==========================================
# STEP 5: SCAN COMPLETE DATASET
# ==========================================

def scan_dataset():

    records = []

    print("\nSTARTING IMAGE QUALITY ANALYSIS")

    print("=" * 60)

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    for split in SPLITS:

        split_path = DATASET_PATH / split

        print(f"\nScanning: {split}")

        if not split_path.exists():

            print("Missing folder:", split_path)

            continue

        categories = sorted(
            folder
            for folder in split_path.iterdir()
            if folder.is_dir()
        )

        for category_path in categories:

            category = category_path.name

            image_paths = sorted(
                path
                for path in category_path.iterdir()
                if (
                    path.is_file()
                    and path.suffix.lower()
                    in IMAGE_EXTENSIONS
                )
            )

            print(
                f"  {category}: "
                f"{len(image_paths)} images"
            )

            for image_path in image_paths:

                result = inspect_image(
                    image_path,
                    split,
                    category
                )

                records.append(result)

    return records


# ==========================================
# STEP 6: GENERATE CSV REPORT
# ==========================================

def generate_report(records):

    df = pd.DataFrame(records)

    report_path = (
        OUTPUT_DIR
        / "image_quality_report.csv"
    )

    df.to_csv(
        report_path,
        index=False
    )

    print("\nIMAGE QUALITY REPORT")

    print("Total images:", len(df))

    for status in [
        "Good",
        "Suspicious",
        "Corrupted"
    ]:

        count = (
            df["Status"] == status
        ).sum()

        print(f"{status} images: {count}")

    print("\nReport saved at:")

    print(report_path)

    return df


# ==========================================
# STEP 7: GENERATE CATEGORY SUMMARY
# ==========================================

def generate_category_summary(df):

    summary = (
        df.groupby(
            ["Split", "Category", "Status"]
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "category_quality_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\nCATEGORY QUALITY SUMMARY")

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nSummary saved at:")

    print(summary_path)


# ==========================================
# STEP 8: GENERATE ISSUE SUMMARY
# ==========================================

def generate_issue_summary(df):

    issue_counter = Counter()

    suspicious_df = df[
        df["Status"] == "Suspicious"
    ]

    for issues in suspicious_df["Issues"]:

        if not issues:
            continue

        for issue in issues.split(","):

            issue_counter[issue.strip()] += 1

    issue_records = [
        {
            "Issue": issue,
            "Number of Images": count
        }
        for issue, count in issue_counter.items()
    ]

    issue_df = pd.DataFrame(
        issue_records
    )

    if not issue_df.empty:

        issue_df = issue_df.sort_values(
            by="Number of Images",
            ascending=False
        )

    issue_path = (
        OUTPUT_DIR
        / "quality_issue_summary.csv"
    )

    issue_df.to_csv(
        issue_path,
        index=False
    )

    print("\nQUALITY ISSUE SUMMARY")

    if not issue_df.empty:

        print(
            issue_df.to_string(
                index=False
            )
        )

    print("\nIssue report saved at:")

    print(issue_path)


# ==========================================
# STEP 9: CREATE QUALITY VISUALIZATION
# ==========================================

def create_visualization(df):

    status_counts = (
        df["Status"]
        .value_counts()
        .reindex(
            ["Good", "Suspicious", "Corrupted"],
            fill_value=0
        )
    )

    plt.figure(figsize=(9, 6))

    status_counts.plot(
        kind="bar"
    )

    plt.title(
        "Image Quality Analysis"
    )

    plt.xlabel(
        "Image Status"
    )

    plt.ylabel(
        "Number of Images"
    )

    plt.xticks(
        rotation=0
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "image_quality_distribution.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("\nVisualization saved at:")

    print(output_path)


# ==========================================
# STEP 10: CREATE CONTACT SHEET
# ==========================================

def create_contact_sheet(
    image_records,
    split,
    category,
    page_number
):

    """
    Generate a contact sheet containing
    suspicious images from one category.

    Each sheet contains a maximum of 20 images.
    """

    sheet_width = (
        COLUMNS * CARD_WIDTH
    )

    sheet_height = (
        ROWS * CARD_HEIGHT
        + HEADER_HEIGHT
    )

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    # Header

    draw.text(
        (20, 15),
        f"{category} | {split} | Page {page_number}",
        fill="black"
    )

    for index, record in enumerate(image_records):

        row = index // COLUMNS

        column = index % COLUMNS

        x = column * CARD_WIDTH

        y = (
            HEADER_HEIGHT
            + row * CARD_HEIGHT
        )

        # Draw card background

        draw.rectangle(
            [
                x + 5,
                y + 5,
                x + CARD_WIDTH - 5,
                y + CARD_HEIGHT - 5
            ],
            outline="gray",
            width=1
        )

        # Load thumbnail

        try:

            with Image.open(
                record["Image Path"]
            ) as img:

                img = ImageOps.exif_transpose(img)

                img = img.convert("RGB")

                thumbnail = ImageOps.fit(
                    img,
                    THUMBNAIL_SIZE
                )

            image_x = (
                x
                + (CARD_WIDTH - THUMBNAIL_SIZE[0]) // 2
            )

            image_y = y + 35

            sheet.paste(
                thumbnail,
                (image_x, image_y)
            )

        except Exception:

            draw.text(
                (x + 20, y + 70),
                "Unable to load image",
                fill="red"
            )

        # Image information

        filename = record["Image"]

        issues = record["Issues"]

        text_y = y + 245

        draw.text(
            (x + 12, text_y),
            filename[:45],
            fill="black"
        )

        draw.text(
            (x + 12, text_y + 20),
            f"Issues: {issues[:42]}",
            fill="red"
        )

    # Save sheet

    filename = (
        f"{category}_{split.replace(' ', '_')}"
        f"_page_{page_number}.jpg"
    )

    output_path = (
        CONTACT_SHEET_DIR
        / filename
    )

    sheet.save(
        output_path,
        quality=90
    )

    print("Contact sheet saved:", output_path)


# ==========================================
# STEP 11: GENERATE ALL CONTACT SHEETS
# ==========================================

def generate_contact_sheets(df):

    print("\nGENERATING SUSPICIOUS IMAGE CONTACT SHEETS")

    suspicious_df = df[
        df["Status"] == "Suspicious"
    ]

    if suspicious_df.empty:

        print("No suspicious images found!")

        return

    total_sheets = 0

    for split in SPLITS:

        split_df = suspicious_df[
            suspicious_df["Split"] == split
        ]

        categories = sorted(
            split_df["Category"].unique()
        )

        for category in categories:

            category_df = split_df[
                split_df["Category"] == category
            ]

            records = category_df.to_dict(
                orient="records"
            )

            total_images = len(records)

            total_pages = math.ceil(
                total_images / IMAGES_PER_SHEET
            )

            print(
                f"\n{split} - {category}: "
                f"{total_images} suspicious images"
            )

            for page in range(total_pages):

                start = (
                    page * IMAGES_PER_SHEET
                )

                end = (
                    start + IMAGES_PER_SHEET
                )

                page_records = records[
                    start:end
                ]

                create_contact_sheet(
                    page_records,
                    split,
                    category,
                    page + 1
                )

                total_sheets += 1

    print("\nTotal contact sheets:", total_sheets)

    print("Contact sheets directory:")

    print(CONTACT_SHEET_DIR)


# ==========================================
# STEP 12: MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    records = scan_dataset()

    if not records:

        print("No images found!")

    else:

        df = generate_report(records)

        generate_category_summary(df)

        generate_issue_summary(df)

        create_visualization(df)

        generate_contact_sheets(df)

        print("\n" + "=" * 60)

        print("IMAGE QUALITY ANALYSIS COMPLETED")

        print("=" * 60)
