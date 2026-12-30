
import sys
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# STEP 1: Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "saved" / "flower_cnn.keras"

OUTPUT_DIR = BASE_DIR / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# STEP 2: Import testing dataset

from preprocessing.load_data import (
    test_dataset,
    class_names
)


# STEP 3: Load trained model

print("\nLoading trained CNN model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Trained model loaded successfully!")

model.summary()


# STEP 4: Evaluate model

print("\nEvaluating model on testing data...")

test_loss, test_accuracy = model.evaluate(
    test_dataset
)

print("\n========== TEST RESULTS ==========")

print("Test Loss:", round(test_loss, 4))

print(
    "Test Accuracy:",
    round(test_accuracy * 100, 2),
    "%"
)


# STEP 5: Generate predictions

print("\nGenerating predictions...")

predictions = model.predict(
    test_dataset
)

predicted_labels = tf.argmax(
    predictions,
    axis=1
).numpy()


# STEP 6: Get actual labels

actual_labels = []

for images, labels in test_dataset:

    actual_labels.extend(
        labels.numpy()
    )

actual_labels = tf.convert_to_tensor(
    actual_labels
).numpy()


print("Total predictions:", len(predicted_labels))

print("Total actual labels:", len(actual_labels))


# STEP 7: Classification report

print("\nGenerating classification report...")

report = classification_report(

    actual_labels,

    predicted_labels,

    target_names=class_names,

    zero_division=0

)

print("\n========== CLASSIFICATION REPORT ==========")

print(report)


# Save classification report as TXT

REPORT_PATH = OUTPUT_DIR / "classification_report.txt"

with open(REPORT_PATH, "w") as file:

    file.write(report)

print("Classification report saved:", REPORT_PATH)


# Save classification report as CSV

report_dict = classification_report(

    actual_labels,

    predicted_labels,

    target_names=class_names,

    output_dict=True,

    zero_division=0

)

report_df = pd.DataFrame(report_dict).transpose()

CSV_PATH = OUTPUT_DIR / "classification_report.csv"

report_df.to_csv(CSV_PATH)

print("Classification CSV saved:", CSV_PATH)


# STEP 8: Generate confusion matrix

print("\nGenerating confusion matrix...")

cm = confusion_matrix(

    actual_labels,

    predicted_labels

)


# Create figure and axis

fig, ax = plt.subplots(
    figsize=(12, 10)
)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=class_names

)

disp.plot(

    ax=ax,

    cmap="Blues",

    xticks_rotation=45,

    values_format="d"

)

ax.set_title(
    "Flower Classification Confusion Matrix"
)

plt.tight_layout()


# Save confusion matrix

CONFUSION_PATH = OUTPUT_DIR / "confusion_matrix.png"

fig.savefig(

    CONFUSION_PATH,

    dpi=300,

    bbox_inches="tight"

)

plt.close(fig)

print("Confusion matrix saved:", CONFUSION_PATH)


print("\n========== EVALUATION COMPLETED ==========")
