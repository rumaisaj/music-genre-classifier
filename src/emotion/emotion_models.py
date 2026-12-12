# src/emotion/emotion_models.py
# The two emotion networks: MLP (on 86 numbers) and CNN (on the Mel Spectrogram).

from tensorflow import keras
from tensorflow.keras import layers

from emotion_features import N_MELS, MEL_FRAMES, VECTOR_SIZE


def _compile(model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mlp(num_classes):
    model = keras.Sequential([
        layers.Input(shape=(VECTOR_SIZE,)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="emotion_mlp")
    return _compile(model)


def build_cnn(num_classes):
    model = keras.Sequential([
        layers.Input(shape=(N_MELS, MEL_FRAMES, 1)),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ], name="emotion_cnn")
    return _compile(model)