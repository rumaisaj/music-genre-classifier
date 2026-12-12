# src/emotion/train_emotion.py
# Step 5 of the emotion feature: trains one emotion model and tests it on unseen actors.
#
# How to run:   python src/emotion/train_emotion.py  <mlp or cnn>  <4 or 7>
#   4 = angry, happy, neutral, sad          7 = all seven emotions of UrduSER

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from emotion_features import ALL_EMOTIONS, N_MELS, MEL_FRAMES
from emotion_models import build_mlp, build_cnn

BASE_DIR = Path(__file__).resolve().parents[2]
FEATURES = BASE_DIR / "features" / "emotion"
MODELS = BASE_DIR / "models" / "emotion"
RESULTS = BASE_DIR / "results" / "emotion"

LABEL_SETS = {"4": ["angry", "happy", "neutral", "sad"], "7": ALL_EMOTIONS}


def load(split, kind, names):
    """Loads one split and keeps only the chosen emotions (labels become 0, 1, 2...)."""
    labels_all = np.load(FEATURES / f"urduser_{split}_labels.npy")
    keep = [ALL_EMOTIONS.index(n) for n in names]
    mask = np.isin(labels_all, keep)
    new_number = {old: i for i, old in enumerate(keep)}

    y = np.array([new_number[v] for v in labels_all[mask]])
    X = np.load(FEATURES / f"urduser_{split}_{kind}.npy")[mask].astype(np.float32)
    clips = np.load(FEATURES / f"urduser_{split}_clips.npy")[mask]
    if kind == "mel":
        X = X[..., np.newaxis]                      # add the channel: (N, 64, 188, 1)
    return X, y, clips


def clip_level(probs, y, clips):
    """Average the window probabilities of every clip, then pick the emotion."""
    true_list, pred_list = [], []
    for clip in np.unique(clips):
        mask = clips == clip
        pred_list.append(int(np.argmax(probs[mask].mean(axis=0))))
        true_list.append(int(y[mask][0]))
    return np.array(true_list), np.array(pred_list)


def spec_augment(x, y):
    """Hides a random band of frequencies and a random band of time (training only)."""
    f = tf.random.uniform([], 0, 12, dtype=tf.int32)
    f0 = tf.random.uniform([], 0, N_MELS - f + 1, dtype=tf.int32)
    t = tf.random.uniform([], 0, 30, dtype=tf.int32)
    t0 = tf.random.uniform([], 0, MEL_FRAMES - t + 1, dtype=tf.int32)
    freq_index = tf.range(N_MELS)[:, None, None]
    time_index = tf.range(MEL_FRAMES)[None, :, None]
    mask = ((freq_index >= f0) & (freq_index < f0 + f)) | ((time_index >= t0) & (time_index < t0 + t))
    return tf.where(mask, tf.zeros_like(x), x), y


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("mlp", "cnn") or sys.argv[2] not in LABEL_SETS:
        print("Usage:  python src/emotion/train_emotion.py  <mlp or cnn>  <4 or 7>")
        return
    kind_name, set_name = sys.argv[1], sys.argv[2]
    names = LABEL_SETS[set_name]
    kind = "vec" if kind_name == "mlp" else "mel"
    tag = f"urduser_{kind_name}_{set_name}"
    keras.utils.set_random_seed(42)

    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # 1. Load the data
    X_train, y_train, _ = load("train", kind, names)
    X_val, y_val, _ = load("val", kind, names)
    X_test, y_test, test_clips = load("test", kind, names)
    print(f"Model: {kind_name.upper()} | emotions: {names}")
    print("Windows (train / val / test):", len(y_train), len(y_val), len(y_test))
    print("Input shape:", X_train.shape)
    print("Windows per emotion in train:",
          {n: int((y_train == i).sum()) for i, n in enumerate(names)})

    # 2. Prepare the model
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

    # 3. Test on the unseen actors
    probs = model.predict(X_test, batch_size=64, verbose=0)
    window_acc = float((np.argmax(probs, axis=1) == y_test).mean())
    true_clips, pred_clips = clip_level(probs, y_test, test_clips)
    clip_acc = float((true_clips == pred_clips).mean())

    labels = list(range(len(names)))
    report = classification_report(true_clips, pred_clips, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(true_clips, pred_clips, labels=labels)

    print("\n===== RESULTS (test set: actors 1 and 6, never seen in training) =====")
    print(f"Best validation accuracy: {best_val * 100:.2f}%")
    print(f"Chance level            : {100 / len(names):.1f}%")
    print(f"Window-level accuracy   : {window_acc * 100:.2f}%")
    print(f"Clip-level accuracy     : {clip_acc * 100:.2f}%   ({len(true_clips)} test clips)")
    print(f"Macro F1 (clip level)   : {report['macro avg']['f1-score'] * 100:.2f}%")
    print("\nPer emotion (clip level):")
    print(f"{'emotion':<10}{'precision':>10}{'recall':>9}{'f1':>8}")
    for n in names:
        r = report[n]
        print(f"{n:<10}{r['precision'] * 100:>9.1f}%{r['recall'] * 100:>8.1f}%{r['f1-score'] * 100:>7.1f}%")
    print("\nConfusion matrix (rows = real emotion, columns = predicted):")
    print(pd.DataFrame(cm, index=names, columns=names).to_string())

    with open(RESULTS / f"{tag}.json", "w") as f:
        json.dump({
            "model": kind_name.upper(),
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