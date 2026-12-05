# src/train_mlp.py
# Trains the MLP on MFCC features and evaluates it on unseen test tracks.

import json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")                      # save plots without opening windows
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

import config
from model_defs import build_mlp


def load(split):
    X = np.load(config.FEATURES_DIR / f"{split}_mfcc.npy")
    y = np.load(config.FEATURES_DIR / f"{split}_labels.npy")
    ids = np.load(config.FEATURES_DIR / f"{split}_track_ids.npy")
    return X, y, ids


def track_level_accuracy(probs, labels, track_ids):
    """Average the segment probabilities of each track, then pick a genre."""
    true_list, pred_list = [], []
    for track in np.unique(track_ids):
        mask = track_ids == track
        avg_probs = probs[mask].mean(axis=0)
        pred_list.append(int(np.argmax(avg_probs)))
        true_list.append(int(labels[mask][0]))
    true_arr, pred_arr = np.array(true_list), np.array(pred_list)
    return float((true_arr == pred_arr).mean()), true_arr, pred_arr


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    config.RESULTS_DIR.mkdir(exist_ok=True)

    # 1. Load data
    X_train, y_train, _ = load("train")
    X_val, y_val, _ = load("val")
    X_test, y_test, test_ids = load("test")
    print("Train / Val / Test segments:", len(y_train), len(y_val), len(y_test))

    # 2. Scale features (fit on TRAIN only) and save the scaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    joblib.dump(scaler, config.MODELS_DIR / "mlp_scaler.joblib")

    # 3. Build and train the model
    model = build_mlp()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, verbose=1),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=64,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(config.MODELS_DIR / "mlp_model.keras")

    # 4. Evaluate on the unseen TEST set
    probs = model.predict(X_test, verbose=0)
    seg_acc = float((np.argmax(probs, axis=1) == y_test).mean())
    trk_acc, true_tracks, pred_tracks = track_level_accuracy(probs, y_test, test_ids)

    print("\n===== MLP RESULTS (test set) =====")
    print(f"Segment-level accuracy: {seg_acc * 100:.2f}%")
    print(f"Track-level accuracy  : {trk_acc * 100:.2f}%")

    # 5. Save the confusion matrix (track level)
    cm = confusion_matrix(true_tracks, pred_tracks, labels=range(len(config.GENRES)))
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=config.GENRES).plot(
        ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"MLP Confusion Matrix (track level, accuracy {trk_acc * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "mlp_confusion_matrix.png", dpi=150)
    plt.close()

    # 6. Save the training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("MLP Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("MLP Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "mlp_training_curves.png", dpi=150)
    plt.close()

    # 7. Save the numbers (the Streamlit app will read this file)
    with open(config.RESULTS_DIR / "mlp_results.json", "w") as f:
        json.dump({
            "model": "MLP",
            "segment_accuracy": seg_acc,
            "track_accuracy": trk_acc,
            "confusion_matrix": cm.tolist(),
            "genres": config.GENRES,
        }, f, indent=2)

    print("\nSaved: models/mlp_model.keras, models/mlp_scaler.joblib")
    print("Saved: results/mlp_results.json, mlp_confusion_matrix.png, mlp_training_curves.png")


if __name__ == "__main__":
    main()