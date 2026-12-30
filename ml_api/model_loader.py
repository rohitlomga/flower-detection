
from pathlib import Path
import tensorflow as tf

# Get the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model location
MODEL_PATH = BASE_DIR / "models" / "saved" / "flower_cnn.keras"

# Global model variable
model = None


def load_model():
    global model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Flower classification model loaded successfully!")
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)

    return model


def get_model():
    if model is None:
        raise RuntimeError("Model has not been loaded yet.")

    return model
