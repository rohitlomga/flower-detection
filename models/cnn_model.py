
import tensorflow as tf
from tensorflow.keras import layers, models


# STEP 1: Define CNN model

def create_cnn_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(224, 224, 3)),

        # First Convolution Block
        layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Second Convolution Block
        layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Third Convolution Block
        layers.Conv2D(
            filters=128,
            kernel_size=(3, 3),
            activation="relu"
        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convert feature maps into a vector
        layers.GlobalAveragePooling2D(),

        # Fully Connected Layer
        layers.Dense(
            128,
            activation="relu"
        ),

        # Dropout to reduce overfitting
        layers.Dropout(0.5),

        # Output layer: 10 flower categories
        layers.Dense(
            10,
            activation="softmax"
        )

    ])

    return model



def compile_cnn_model(model):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    return model


# STEP 2: Create model


if __name__ == "__main__":

    model = create_cnn_model()

    model = compile_cnn_model(model)

    model.summary()

