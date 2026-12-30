
import sys
import csv
import random

import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path


# =====================================================
# STEP 1: PROJECT PATHS AND IMPORTS
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

# Add project root to Python import path
sys.path.insert(0, str(BASE_DIR))

from preprocessing.load_data import (
    test_dataset,
    class_names,
    TEST_FILE_PATHS
)


# =====================================================
# STEP 2: LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "saved"
    / "flower_cnn.keras"
)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nModel loaded successfully!")


# =====================================================
# STEP 3: FIND INCORRECT PREDICTIONS
# =====================================================

misclassified_images = []

image_index = 0

total_correct = 0
total_incorrect = 0

print("\nAnalyzing testing dataset...")


for images, labels in test_dataset:

    # Get model predictions
    predictions = model.predict(
        images,
        verbose=0
    )

    # Get predicted class indices
    predicted_labels = tf.argmax(
        predictions,
        axis=1
    ).numpy()

    # Get actual class indices
    actual_labels = labels.numpy()

    # Process each image in current batch
    for i in range(len(images)):

        actual = int(actual_labels[i])

        predicted = int(predicted_labels[i])

        # Get original image path
        image_path = TEST_FILE_PATHS[
            image_index + i
        ]

        # Check whether prediction is correct
        if actual != predicted:

            total_incorrect += 1

            # Probability of predicted class
            confidence = float(
                predictions[i][predicted]
            )

            misclassified_images.append({

                "image": images[i].numpy(),

                "actual": actual,

                "predicted": predicted,

                "confidence": confidence,

                "path": image_path

            })

        else:

            total_correct += 1

    # Move to next batch
    image_index += len(images)


# =====================================================
# STEP 4: VERIFY IMAGE PATH COUNT
# =====================================================

total_images = image_index

print("\nChecking image paths...")

print("Dataset images:", total_images)

print("Stored image paths:", len(TEST_FILE_PATHS))

assert total_images == len(TEST_FILE_PATHS), (
    "ERROR: Dataset image count and file path "
    "count do not match!"
)

print("Image path verification successful!")


# =====================================================
# STEP 5: PRINT MODEL PERFORMANCE
# =====================================================

accuracy = (
    total_correct / total_images
) * 100 if total_images else 0

error_rate = (
    total_incorrect / total_images
) * 100 if total_images else 0


print("\n===================================")
print("       MISCLASSIFICATION REPORT")
print("===================================")

print("Total testing images:", total_images)

print("Correct predictions:", total_correct)

print("Incorrect predictions:", total_incorrect)

print(f"Accuracy: {accuracy:.2f}%")

print(f"Error rate: {error_rate:.2f}%")

print("===================================")


# =====================================================
# STEP 6: SAVE MISCLASSIFICATION CSV
# =====================================================

CSV_PATH = (
    BASE_DIR
    / "evaluation"
    / "misclassified_images.csv"
)

CSV_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    CSV_PATH,
    mode="w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Image Path",

        "Actual Class",

        "Predicted Class",

        "Confidence",

        "Review Status"

    ])

    for item in misclassified_images:

        writer.writerow([

            item["path"],

            class_names[item["actual"]],

            class_names[item["predicted"]],

            round(
                item["confidence"] * 100,
                2
            ),

            "Pending"

        ])


print("\nMisclassification CSV saved at:")

print(CSV_PATH)


# =====================================================
# STEP 7: PRINT FIRST 20 MISCLASSIFIED IMAGES
# =====================================================

print("\n===================================")
print("     FIRST 20 MISCLASSIFIED IMAGES")
print("===================================")


for index, item in enumerate(
    misclassified_images[:20],
    start=1
):

    print(f"\nImage {index}")

    print(
        "Actual:",
        class_names[item["actual"]]
    )

    print(
        "Predicted:",
        class_names[item["predicted"]]
    )

    print(
        "Confidence:",
        f'{item["confidence"] * 100:.2f}%'
    )

    print(
        "File:",
        item["path"]
    )


# =====================================================
# STEP 8: DISPLAY RANDOM MISCLASSIFIED IMAGES
# =====================================================

NUMBER_OF_IMAGES = min(
    12,
    len(misclassified_images)
)


if NUMBER_OF_IMAGES > 0:

    random_images = random.Random(42).sample(
        misclassified_images,
        NUMBER_OF_IMAGES
    )

    plt.figure(
        figsize=(15, 12)
    )

    for i, item in enumerate(random_images):

        plt.subplot(
            3,
            4,
            i + 1
        )

        plt.imshow(
            item["image"]
        )

        actual_name = class_names[
            item["actual"]
        ]

        predicted_name = class_names[
            item["predicted"]
        ]

        confidence = (
            item["confidence"] * 100
        )

        plt.title(

            f"Actual: {actual_name}\n"

            f"Predicted: {predicted_name}\n"

            f"Confidence: {confidence:.2f}%",

            fontsize=9

        )

        plt.axis("off")


    plt.tight_layout()

    IMAGE_PATH = (
        BASE_DIR
        / "evaluation"
        / "misclassified_images.png"
    )

    plt.savefig(
        IMAGE_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nMisclassified image visualization saved:")

    print(IMAGE_PATH)


else:

    print("\nNo misclassified images found!")


# =====================================================
# STEP 9: COMPLETION
# =====================================================

print("\n===================================")

print("MISCLASSIFICATION ANALYSIS COMPLETED!")

print("===================================")
