# src/emotion/noise_table.py
# Measures the four 4-emotion models on clean and noisy audio and saves one table.
# Same 100 unseen-speaker clips and the same noise as compare_noise.py.

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import librosa
import numpy as np
import pandas as pd
from tensorflow import keras

from emotion_features import SAMPLE_RATE, VECTOR_SIZE, prepare_audio, split_windows, window_features

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "emotion"
OUT = ROOT / "results" / "emotion" / "noise_table.json"
EMOTIONS = ["angry", "happy", "neutral", "sad"]
CLIPS_PER_EMOTION = 25


def hiss(y, snr_db, rng):
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y + rng.randn(len(y)) * rms / (10 ** (snr_db / 20))


CONDITIONS = [
    ("Clean audio", lambda y, r: y),
    ("Hiss noise 30 dB (light)", lambda y, r: hiss(y, 30, r)),
    ("Hiss noise 20 dB (medium)", lambda y, r: hiss(y, 20, r)),
]


def vote(probs):
    """Average the window probabilities of one clip, then pick the emotion."""
    return EMOTIONS[int(probs.mean(axis=0).argmax())]


def main():
    cnn_old = keras.models.load_model(MODELS / "urduser_cnn_4.keras")
    cnn_new = keras.models.load_model(MODELS / "urduser_cnn_4_noise.keras")
    mlp_old = keras.models.load_model(MODELS / "urduser_mlp_4.keras")
    mlp_new = keras.models.load_model(MODELS / "urduser_mlp_4_noise.keras")
    sc_old = joblib.load(MODELS / "urduser_mlp_4_scaler.joblib")
    sc_new = joblib.load(MODELS / "urduser_mlp_4_noise_scaler.joblib")

    for name, model, scaler in (("MLP", mlp_old, sc_old), ("MLP + noise", mlp_new, sc_new)):
        if model.input_shape[-1] != VECTOR_SIZE or scaler.n_features_in_ != VECTOR_SIZE:
            print(f"The {name} model does not use the {VECTOR_SIZE} numbers of emotion_features.py.")
            print("Please send me src/emotion/train_emotion_noise.py and I will adjust this script.")
            return

    files = pd.read_csv(ROOT / "features" / "emotion" / "urduser_files.csv")
    files = files[(files["status"] == "ok") & (files["actor_id"].isin([1, 6]))
                  & (files["emotion"].isin(EMOTIONS))]
    pick = pd.concat([files[files["emotion"] == e].sample(n=CLIPS_PER_EMOTION, random_state=0)
                      for e in EMOTIONS])
    audios = [(r["emotion"], librosa.load(ROOT / r["file"], sr=SAMPLE_RATE, mono=True)[0])
              for _, r in pick.iterrows()]
    print("Clips used:", len(audios))

    names = ["CNN (before)", "CNN + noise training", "MLP (before)", "MLP + noise training"]
    scores = {n: [] for n in names}

    for cond_name, change in CONDITIONS:
        rng = np.random.RandomState(0)
        right = {n: 0 for n in names}
        for truth, y in audios:
            noisy = change(y, rng).astype(np.float32)
            feats = [window_features(w) for w in split_windows(prepare_audio(noisy))]
            vecs = np.array([f[0] for f in feats], dtype=np.float32)
            mels = np.array([f[1] for f in feats], dtype=np.float32)[..., np.newaxis]
            guesses = {
                "CNN (before)": vote(cnn_old.predict(mels, verbose=0)),
                "CNN + noise training": vote(cnn_new.predict(mels, verbose=0)),
                "MLP (before)": vote(mlp_old.predict(sc_old.transform(vecs), verbose=0)),
                "MLP + noise training": vote(mlp_new.predict(sc_new.transform(vecs), verbose=0)),
            }
            for n, g in guesses.items():
                right[n] += int(g == truth)
        for n in names:
            scores[n].append(round(100 * right[n] / len(audios), 1))
        print("done:", cond_name)

    table = pd.DataFrame({"Condition": [c[0] for c in CONDITIONS], **scores})
    print("\n===== ACCURACY ON 100 CLIPS (%) =====")
    print(table.to_string(index=False))

    with open(OUT, "w") as f:
        json.dump({"clips": len(audios), "clips_per_emotion": CLIPS_PER_EMOTION,
                   "conditions": [c[0] for c in CONDITIONS], "models": scores}, f, indent=2)
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()