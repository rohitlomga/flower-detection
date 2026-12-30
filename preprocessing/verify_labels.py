
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


# STEP 1: Project paths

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

OUTPUT_DIR = BASE_DIR / "evaluation" / "label_inspection"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# STEP 2: Configuration

SAMPLES_PER_CATEGORY = 20

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".gif"
}

RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# STEP 3: Find flower categories

train_path = DATASET_PATH / "Training Data"

class_names = sorted(
    folder.name
    for folder in train_path.iterdir()
    if folder.is_dir()
)

print("Flower categories:", class_names)

print("Total categories:", len(class_names))


# STEP 4: Collect images from all dataset splits

category_images = {
    category: []
    for category in class_names
}

for split in SPLITS:

    split_path = DATASET_PATH / split

    print(f"\nScanning: {split}")

    for category in class_names:

        category_path = split_path / category

        if not category_path.exists():
            print("Missing category:", category_path)
            continue

        image_paths = [
            path
            for path in category_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        category_images[category].extend(
            image_paths
        )


# STEP 5: Randomly select images

selected_images = {}

for category, image_paths in category_images.items():

    sample_count = min(
        SAMPLES_PER_CATEGORY,
        len(image_paths)
    )

    selected_images[category] = random.sample(
        image_paths,
        sample_count
    )

    print(
        f"{category}: "
        f"{sample_count} images selected "
        f"from {len(image_paths)} images"
    )


# STEP 6: Generate visualizations

for category, image_paths in selected_images.items():

    if not image_paths:
        print("No images found for:", category)
        continue

    columns = 4

    rows = (
        len(image_paths) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 4)
    )

    axes = axes.flatten()

    for i, image_path in enumerate(image_paths):

        ax = axes[i]

        try:

            with Image.open(image_path) as img:

                img = img.convert("RGB")

                ax.imshow(img)

            ax.set_title(
                f"Label: {category}\n"
                f"{image_path.name[:25]}",
                fontsize=8
            )

        except Exception as e:

            ax.text(
                0.5,
                0.5,
                f"Cannot load image\n{e}",
                ha="center",
                va="center"
            )

        ax.axis("off")

    # Hide unused subplot spaces

    for i in range(len(image_paths), len(axes)):

        axes[i].axis("off")

    fig.suptitle(
        f"Label Inspection: {category}",
        fontsize=16
    )

    plt.tight_layout()

    # Save visualization

    output_path = (
        OUTPUT_DIR
        / f"{category}_inspection.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSaved:", output_path)


# STEP 7: Final summary

print("\n" + "=" * 50)

print("LABEL INSPECTION COMPLETED")

print("=" * 50)

print("Total categories:", len(class_names))

print(
    "Total sampled images:",
    sum(
        len(images)
        for images in selected_images.values()
    )
)

print("Output folder:", OUTPUT_DIR)
