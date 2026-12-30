
import tensorflow as tf
import time

print("TensorFlow Version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

print("\nAvailable GPUs:", gpus)

if gpus:
    print("\nGPU is available!")

    with tf.device("/GPU:0"):
        a = tf.random.normal((3000, 3000))
        b = tf.random.normal((3000, 3000))

        start = time.time()

        c = tf.matmul(a, b)

        # Wait for computation to finish
        _ = c.numpy()

        end = time.time()

    print("Matrix multiplication successful!")
    print("Output shape:", c.shape)
    print("Execution time:", round(end - start, 3), "seconds")

else:
    print("GPU not available. Using CPU.")
