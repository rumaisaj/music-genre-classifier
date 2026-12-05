# src/model_defs.py
# Defines the two neural networks: MLP (for MFCC) and CNN (for Mel Spectrogram).

from tensorflow import keras
from tensorflow.keras import layers

import config

NUM_CLASSES = len(config.GENRES)      # 10 genres
MFCC_SIZE = config.N_MFCC * 2         # mean + std of each MFCC = 40
MEL_HEIGHT = config.N_MELS            # 128
MEL_WIDTH = 130                       # time frames in a 3-second segment


def build_mlp():
    """MLP: learns from the 40 MFCC numbers of a segment."""
    model = keras.Sequential([
        layers.Input(shape=(MFCC_SIZE,)),

        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),

        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="mlp_model")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn():
    """CNN: learns from the Mel Spectrogram image of a segment."""
    model = keras.Sequential([
        layers.Input(shape=(MEL_HEIGHT, MEL_WIDTH, 1)),

        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Final layers
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="cnn_model")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    # Quick test: build both models and print their summaries
    build_mlp().summary()
    build_cnn().summary()
    print("\nBoth models built successfully.")
    