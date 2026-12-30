
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt


# ==========================================================
# STEP 1: CONFIGURE GPU
# ==========================================================

gpus = tf.config.list_physical_devices("GPU")

if gpus:

    try:

        for gpu in gpus:

            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )

        print("GPU detected:", gpus)
        print("GPU memory growth enabled!")

    except RuntimeError as e:

        print("GPU configuration error:", e)

else:

    print("GPU not detected. Using CPU.")


# ==========================================================
# STEP 2: DEFINE DATASET PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR
    / "dataset"
    / "Flower-Classification-Clean-Split"
)

TRAIN_PATH = DATASET_PATH / "Training Data"

VAL_PATH = DATASET_PATH / "Validation Data"

TEST_PATH = DATASET_PATH / "Testing Data"


# ==========================================================
# STEP 3: DEFINE IMAGE PARAMETERS
# ==========================================================

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 32

SEED = 42


# ==========================================================
# STEP 4: LOAD TRAINING DATASET
# ==========================================================

train_dataset = tf.keras.utils.image_dataset_from_directory(

    TRAIN_PATH,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="int",

    shuffle=True,

    seed=SEED

)


# ==========================================================
# STEP 5: GET CLASS NAMES
# ==========================================================

class_names = train_dataset.class_names

print("\nFlower Categories:", class_names)

print("Total Categories:", len(class_names))


# ==========================================================
# STEP 6: LOAD VALIDATION DATASET
# ==========================================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(

    VAL_PATH,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="int",

    class_names=class_names,

    shuffle=False

)


# ==========================================================
# STEP 7: LOAD TESTING DATASET
# ==========================================================

test_dataset = tf.keras.utils.image_dataset_from_directory(

    TEST_PATH,

    image_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="int",

    class_names=class_names,

    shuffle=False

)


print("\nDatasets loaded successfully!")


# ==========================================================
# STEP 8: STORE ORIGINAL TESTING IMAGE PATHS
# ==========================================================

TEST_FILE_PATHS = list(test_dataset.file_paths)

print(
    "\nTotal testing image paths:",
    len(TEST_FILE_PATHS)
)

# Verify image path count

total_test_images = sum(

    len(labels)

    for _, labels in test_dataset

)

print("Total testing images:", total_test_images)

assert len(TEST_FILE_PATHS) == total_test_images, (
    "Testing image paths do not match dataset size!"
)

print("Testing image paths verified successfully!")

print("\nFirst 5 testing image paths:")

for path in TEST_FILE_PATHS[:5]:

    print(path)


# ==========================================================
# STEP 9: NORMALIZE PIXEL VALUES
# ==========================================================

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)


train_dataset = train_dataset.map(

    lambda images, labels: (

        normalization_layer(images),

        labels

    )

)


validation_dataset = validation_dataset.map(

    lambda images, labels: (

        normalization_layer(images),

        labels

    )

)


test_dataset = test_dataset.map(

    lambda images, labels: (

        normalization_layer(images),

        labels

    )

)


print("\nImage normalization completed!")


# ==========================================================
# STEP 10: DEFINE DATA AUGMENTATION
# ==========================================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip(
        "horizontal"
    ),

    tf.keras.layers.RandomRotation(
        0.15
    ),

    tf.keras.layers.RandomZoom(
        0.15
    ),

    tf.keras.layers.RandomTranslation(

        height_factor=0.1,

        width_factor=0.1

    )

])


print("Data augmentation layers created!")


# ==========================================================
# STEP 11: APPLY AUGMENTATION TO TRAINING DATA ONLY
# ==========================================================

def augment_images(images, labels):

    augmented_images = data_augmentation(

        images,

        training=True

    )

    return augmented_images, labels


train_dataset = train_dataset.map(

    augment_images,

    num_parallel_calls=tf.data.AUTOTUNE

)


print("Data augmentation applied to training dataset!")


# ==========================================================
# STEP 12: OPTIMIZE DATASET PERFORMANCE
# ==========================================================

AUTOTUNE = tf.data.AUTOTUNE


train_dataset = train_dataset.prefetch(

    buffer_size=AUTOTUNE

)


validation_dataset = validation_dataset.prefetch(

    buffer_size=AUTOTUNE

)


test_dataset = test_dataset.prefetch(

    buffer_size=AUTOTUNE

)


print("Dataset optimization completed!")


# ==========================================================
# STEP 13: INSPECT ONE TRAINING BATCH
# ==========================================================

images, labels = next(iter(train_dataset))


print("\nImage batch shape:", images.shape)

print("Label batch shape:", labels.shape)

print(
    "Minimum pixel value:",
    tf.reduce_min(images).numpy()
)

print(
    "Maximum pixel value:",
    tf.reduce_max(images).numpy()
)

print(
    "First 10 labels:",
    labels[:10].numpy()
)

print("\nClass names:", class_names)


# ==========================================================
# STEP 14: VISUALIZE DATASET SAMPLES
# ==========================================================

plt.figure(figsize=(12, 8))


for i in range(min(9, len(images))):

    plt.subplot(3, 3, i + 1)

    plt.imshow(images[i].numpy())

    label_index = int(labels[i].numpy())

    plt.title(class_names[label_index])

    plt.axis("off")


plt.tight_layout()


# ==========================================================
# STEP 15: SAVE DATASET VISUALIZATION
# ==========================================================

OUTPUT_PATH = BASE_DIR / "evaluation"

OUTPUT_PATH.mkdir(

    parents=True,

    exist_ok=True

)


IMAGE_PATH = OUTPUT_PATH / "dataset_samples.png"


plt.savefig(

    IMAGE_PATH,

    dpi=150,

    bbox_inches="tight"

)


print("\nDataset visualization saved at:")

print(IMAGE_PATH)


plt.close()


# ==========================================================
# COMPLETED
# ==========================================================

print("\n====================================")

print("DATA LOADING COMPLETED SUCCESSFULLY")

print("====================================")
