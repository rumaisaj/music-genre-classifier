# src/train_cnn.py
# Trains the CNN on Mel Spectrograms and evaluates it on unseen test tracks.

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save plots without opening windows
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

import config
from model_defs import build_cnn
from train_mlp import track_level_accuracy


def load(split):
    X = np.load(config.FEATURES_DIR / f"{split}_mel.npy").astype(np.float32)
    X = X[..., np.newaxis]                 # add channel: (N, 128, 130, 1)
    y = np.load(config.FEATURES_DIR / f"{split}_labels.npy")
    ids = np.load(config.FEATURES_DIR / f"{split}_track_ids.npy")
    return X, y, ids


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    model_path = config.MODELS_DIR / "cnn_model.keras"

    # 1. Load data
    X_train, y_train, _ = load("train")
    X_val, y_val, _ = load("val")
    X_test, y_test, test_ids = load("test")
    print("Train / Val / Test segments:", len(y_train), len(y_val), len(y_test))
    print("Input shape:", X_train.shape)

    # 2. Build and train the model
    model = build_cnn()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=40,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(model_path)                 # best weights were restored above

    # 3. Evaluate on the unseen TEST set
    probs = model.predict(X_test, batch_size=64, verbose=0)
    seg_acc = float((np.argmax(probs, axis=1) == y_test).mean())
    trk_acc, true_tracks, pred_tracks = track_level_accuracy(probs, y_test, test_ids)

    print("\n===== CNN RESULTS (test set) =====")
    print(f"Segment-level accuracy: {seg_acc * 100:.2f}%")
    print(f"Track-level accuracy  : {trk_acc * 100:.2f}%")

    # 4. Save the confusion matrix (track level)
    cm = confusion_matrix(true_tracks, pred_tracks, labels=range(len(config.GENRES)))
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=config.GENRES).plot(
        ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"CNN Confusion Matrix (track level, accuracy {trk_acc * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "cnn_confusion_matrix.png", dpi=150)
    plt.close()

    # 5. Save the training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("CNN Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("CNN Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "cnn_training_curves.png", dpi=150)
    plt.close()

    # 6. Save the numbers (the Streamlit app will read this file)
    with open(config.RESULTS_DIR / "cnn_results.json", "w") as f:
        json.dump({
            "model": "CNN",
            "segment_accuracy": seg_acc,
            "track_accuracy": trk_acc,
            "confusion_matrix": cm.tolist(),
            "genres": config.GENRES,
        }, f, indent=2)

    print("\nSaved: models/cnn_model.keras")
    print("Saved: results/cnn_results.json, cnn_confusion_matrix.png, cnn_training_curves.png")


if __name__ == "__main__":
    main()