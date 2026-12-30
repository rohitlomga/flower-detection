
from pathlib import Path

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

total_images = 0

for split in SPLITS:

    split_path = DATASET_PATH / split

    print(f"\n{split}")
    print("-" * 40)

    split_total = 0

    for category in sorted(split_path.iterdir()):

        if not category.is_dir():
            continue

        count = sum(
            1 for file in category.iterdir()
            if file.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            }
        )

        print(f"{category.name}: {count}")

        split_total += count

    print("Split total:", split_total)

    total_images += split_total

print("\nTOTAL CLEAN IMAGES:", total_images)
