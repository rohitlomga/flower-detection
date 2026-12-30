
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from preprocessing.load_data import (
    train_dataset,
    validation_dataset,
    test_dataset,
    class_names
)

from models.cnn_model import (
    create_cnn_model,
    compile_cnn_model
)


# STEP 1: Project paths

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "saved"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = MODEL_DIR / "flower_cnn.keras"


# STEP 2: Create CNN model

print("\nCreating CNN model...")

model = create_cnn_model()

model = compile_cnn_model(model)

model.summary()


# STEP 3: Define callbacks

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_loss",
    save_best_only=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)


# STEP 4: Train the model

print("\nStarting CNN training...")

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=30,

    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]

)


# STEP 5: Save final model

model.save(MODEL_PATH)

print("\nTraining completed!")

print("Model saved at:", MODEL_PATH)


# STEP 6: Plot accuracy

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Model Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.savefig(
    BASE_DIR / "evaluation" / "training_accuracy.png"
)

plt.close()


# STEP 7: Plot loss

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Model Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.savefig(
    BASE_DIR / "evaluation" / "training_loss.png"
)

plt.close()


print("\nTraining graphs saved successfully!")
