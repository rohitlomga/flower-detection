from pathlib import Path

OUTPUT_PATH = Path(
    r"C:\Users\Lenovo\Documents\Flower detection\datasets\Flower Classification V2\Flower-Classification-Split"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


for split in [
    "Training Data",
    "Validation Data",
    "Testing Data"
]:

    split_path = OUTPUT_PATH / split

    total = 0

    print(f"\n{split}")

    for category_folder in sorted(split_path.iterdir()):

        if category_folder.is_dir():

            count = sum(
                1 for file in category_folder.iterdir()
                if file.suffix.lower() in IMAGE_EXTENSIONS
            )

            total += count

            print(category_folder.name, ":", count)

    print("Total:", total)