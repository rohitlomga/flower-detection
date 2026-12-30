
import numpy as np
import tensorflow as tf

from PIL import Image

from ml_api.model_loader import get_model


# Image configuration
IMAGE_SIZE = (224, 224)


# Flower class names
# We will replace these with your actual dataset classes.
CLASS_NAMES = [
    "Aster",
    "Daisy",
    "Iris",
    "Lavender",
    "Lily",
    "Marigold",
    "Orchid",
    "Poppy",
    "Rose",
    "Sunflower"
]


def preprocess_image(image: Image.Image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert image to NumPy array
    image_array = np.array(image, dtype=np.float32)

    # Normalize pixel values
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def predict_flower(image: Image.Image):

    model = get_model()

    # Preprocess uploaded image
    processed_image = preprocess_image(image)

    # Model prediction
    predictions = model.predict(
        processed_image,
        verbose=0
    )

    # Get predicted class index
    predicted_index = int(np.argmax(predictions[0]))

    # Get confidence
    confidence = float(predictions[0][predicted_index])

    # Get flower name
    flower_name = CLASS_NAMES[predicted_index]

    return {
        "flower_name": flower_name,
        "confidence": round(confidence * 100, 2),
        "predicted_index": predicted_index
    }
