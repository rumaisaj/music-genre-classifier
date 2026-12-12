# src/emotion/train_emotion_noise.py
# Same training as train_emotion.py, but the training data = clean + noisy windows.
# Validation and test data stay clean (same speakers as before), so the comparison is fair.
#
# How to run:   python src/emotion/train_emotion_noise.py  <mlp or cnn>  4

import json
import sys

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from emotion_models import build_mlp, build_cnn
from train_emotion import (load, clip_level, spec_augment,
                           LABEL_SETS, MODELS, RESULTS)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("mlp", "cnn") or sys.argv[2] not in LABEL_SETS:
        print("Usage:  python src/emotion/train_emotion_noise.py  <mlp or cnn>  4")
        return
    kind_name, set_name = sys.argv[1], sys.argv[2]
    names = LABEL_SETS[set_name]
    kind = "vec" if kind_name == "mlp" else "mel"
    tag = f"urduser_{kind_name}_{set_name}_noise"          # new name, old models are safe
    keras.utils.set_random_seed(42)

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load the data: clean train + noisy train
    X_clean, y_clean, _ = load("train", kind, names)
    X_noisy, y_noisy, _ = load("train_noisy", kind, names)
    X_train = np.concatenate([X_clean, X_noisy])
    y_train = np.concatenate([y_clean, y_noisy])
    del X_clean, X_noisy

    X_val, y_val, _ = load("val", kind, names)
    X_test, y_test, test_clips = load("test", kind, names)
    print(f"Model: {kind_name.upper()} + noise | emotions: {names}")
    print("Windows (train / val / test):", len(y_train), len(y_val), len(y_test))
    print("Of the train windows, noisy ones:", len(y_noisy))
    print("Input shape:", X_train.shape)

    # 2. Train
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=12,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
    ]
    if kind_name == "mlp":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        joblib.dump(scaler, MODELS / f"{tag}_scaler.joblib")
        model = build_mlp(len(names))
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=100, batch_size=64, callbacks=callbacks, verbose=2)
    else:
        model = build_cnn(len(names))
        train_data = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                      .shuffle(len(y_train), seed=42).map(spec_augment)
                      .batch(32).prefetch(tf.data.AUTOTUNE))
        val_data = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(64)
        history = model.fit(train_data, validation_data=val_data,
                            epochs=60, callbacks=callbacks, verbose=2)

    model.save(MODELS / f"{tag}.keras")
    best_val = max(history.history["val_accuracy"])

    # 3. Test on the unseen actors (clean clips)
    probs = model.predict(X_test, batch_size=64, verbose=0)
    window_acc = float((np.argmax(probs, axis=1) == y_test).mean())
    true_clips, pred_clips = clip_level(probs, y_test, test_clips)
    clip_acc = float((true_clips == pred_clips).mean())

    labels = list(range(len(names)))
    report = classification_report(true_clips, pred_clips, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(true_clips, pred_clips, labels=labels)

    print("\n===== RESULTS (clean test clips of actors 1 and 6) =====")
    print(f"Best validation accuracy: {best_val * 100:.2f}%")
    print(f"Window-level accuracy   : {window_acc * 100:.2f}%")
    print(f"Clip-level accuracy     : {clip_acc * 100:.2f}%   ({len(true_clips)} test clips)")
    print(f"Macro F1 (clip level)   : {report['macro avg']['f1-score'] * 100:.2f}%")
    print("\nConfusion matrix (rows = real emotion, columns = predicted):")
    print(pd.DataFrame(cm, index=names, columns=names).to_string())

    with open(RESULTS / f"{tag}.json", "w") as f:
        json.dump({
            "model": kind_name.upper() + " (noise augmentation)",
            "dataset": "UrduSER",
            "emotions": names,
            "test_actors": [1, 6],
            "window_accuracy": window_acc,
            "clip_accuracy": clip_acc,
            "macro_f1": report["macro avg"]["f1-score"],
            "best_val_accuracy": float(best_val),
            "report": report,
            "confusion_matrix": cm.tolist(),
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        }, f, indent=2)
    print(f"\nSaved: models/emotion/{tag}.keras and results/emotion/{tag}.json")


if __name__ == "__main__":
    main()