from pathlib import Path

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE = 64
MODEL_PATH = Path(__file__).resolve().parent / "autoencoder.h5"
TRAIN_LIMIT = 20000


def add_noise(images: np.ndarray, noise_factor: float = 0.35) -> np.ndarray:
    """Add simple Gaussian noise and keep pixel values in the valid range."""
    noise = np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy_images = images + noise_factor * noise
    return np.clip(noisy_images, 0.0, 1.0)


def build_autoencoder() -> keras.Model:
    """Create a small convolutional autoencoder for grayscale images."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # Encoder
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 2), padding="same")(x)
    x = layers.Conv2D(16, (3, 3), activation="relu", padding="same")(x)
    encoded = layers.MaxPooling2D((2, 2), padding="same")(x)

    # Decoder
    x = layers.Conv2D(16, (3, 3), activation="relu", padding="same")(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.UpSampling2D((2, 2))(x)
    outputs = layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same")(x)

    model = keras.Model(inputs, outputs, name="mnist_autoencoder")
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


def load_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Load MNIST, resize it to 64x64, normalize it, and create noisy images."""
    (x_train, _), _ = keras.datasets.mnist.load_data()
    x_train = x_train[:TRAIN_LIMIT]
    x_train = x_train.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, axis=-1)
    x_train = keras.ops.image.resize(x_train, (IMG_SIZE, IMG_SIZE)).numpy()
    x_train_noisy = add_noise(x_train)
    return x_train_noisy, x_train


def train_and_save_model() -> keras.Model:
    """Train the autoencoder and save it to disk."""
    x_train_noisy, x_train = load_training_data()
    model = build_autoencoder()

    model.fit(
        x_train_noisy,
        x_train,
        epochs=3,
        batch_size=128,
        shuffle=True,
        validation_split=0.1,
        verbose=1,
    )

    model.save(MODEL_PATH)
    return model


def get_autoencoder() -> keras.Model:
    """Load the saved model if it matches the current image size; otherwise retrain."""
    if MODEL_PATH.exists():
        model = keras.models.load_model(MODEL_PATH)
        if model.input_shape[1:3] == (IMG_SIZE, IMG_SIZE):
            return model
    return train_and_save_model()
