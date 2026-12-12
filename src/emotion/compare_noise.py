# src/emotion/compare_noise.py
# Runs the OLD CNN and the NEW noise CNN on the same unseen-speaker clips,
# in clean and noisy conditions, and prints them side by side.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import librosa
from tensorflow import keras

from emotion_features import SAMPLE_RATE, prepare_audio, split_windows, window_features

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "emotion"
EMOTIONS = ["angry", "happy", "neutral", "sad"]
CLIPS_PER_EMOTION = 25

old = keras.models.load_model(MODELS / "urduser_cnn_4.keras")
new = keras.models.load_model(MODELS / "urduser_cnn_4_noise.keras")


def hiss(y, snr_db, rng):
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y + rng.randn(len(y)) * rms / (10 ** (snr_db / 20))


def rumble(y, snr_db, rng):
    noise = np.convolve(rng.randn(len(y)), np.ones(32) / 32, mode="same")
    noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-9)
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y + noise * rms / (10 ** (snr_db / 20))


CONDITIONS = {
    "clean":            lambda y, r: y,
    "hiss 30 dB":       lambda y, r: hiss(y, 30, r),
    "hiss 20 dB":       lambda y, r: hiss(y, 20, r),
    "hiss 10 dB":       lambda y, r: hiss(y, 10, r),
    "rumble 20 dB":     lambda y, r: rumble(y, 20, r),
    "rumble 10 dB":     lambda y, r: rumble(y, 10, r),
}

files = pd.read_csv(ROOT / "features" / "emotion" / "urduser_files.csv")
files = files[(files["status"] == "ok") & (files["actor_id"].isin([1, 6]))
              & (files["emotion"].isin(EMOTIONS))]
pick = pd.concat([files[files["emotion"] == e].sample(n=CLIPS_PER_EMOTION, random_state=0)
                  for e in EMOTIONS])
audios = [(r["emotion"], librosa.load(ROOT / r["file"], sr=SAMPLE_RATE, mono=True)[0])
          for _, r in pick.iterrows()]
true = [t for t, _ in audios]


def predict(model, mels):
    return EMOTIONS[int(model.predict(mels, verbose=0).mean(axis=0).argmax())]


print(f"{'condition':14s} {'OLD acc':>8s} {'NEW acc':>8s}   OLD predicted  |  NEW predicted")
for name, change in CONDITIONS.items():
    rng = np.random.RandomState(0)
    old_p, new_p = [], []
    for _, y in audios:
        noisy = change(y, rng).astype(np.float32)
        windows = split_windows(prepare_audio(noisy))
        mels = np.array([window_features(w)[1] for w in windows], dtype=np.float32)[..., np.newaxis]
        old_p.append(predict(old, mels))
        new_p.append(predict(new, mels))
    acc_old = np.mean([p == t for p, t in zip(old_p, true)]) * 100
    acc_new = np.mean([p == t for p, t in zip(new_p, true)]) * 100
    c_old = pd.Series(old_p).value_counts().to_dict()
    c_new = pd.Series(new_p).value_counts().to_dict()
    print(f"{name:14s} {acc_old:7.1f}% {acc_new:7.1f}%   {c_old}  |  {c_new}")