# src/emotion/robustness_test.py
# Tests how much the CNN accuracy drops when the unseen-speaker clips are changed
# to look more like real recordings (noise, quiet voice, phone microphone).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import librosa

import predict_emotion as pe
from emotion_features import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[2]
CLIPS_PER_EMOTION = 20
rng = np.random.RandomState(0)


def add_noise(y, snr_db):
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y + rng.randn(len(y)) * rms / (10 ** (snr_db / 20))


def phone_mic(y):
    low = librosa.resample(y, orig_sr=SAMPLE_RATE, target_sr=8000)
    return librosa.resample(low, orig_sr=8000, target_sr=SAMPLE_RATE)


CONDITIONS = {
    "original": lambda y: y,
    "quiet voice (x0.05)": lambda y: y * 0.05,
    "noise 20 dB": lambda y: add_noise(y, 20),
    "noise 10 dB": lambda y: add_noise(y, 10),
    "phone microphone": phone_mic,
    "2 s silence added": lambda y: np.concatenate([np.zeros(2 * SAMPLE_RATE), y, np.zeros(2 * SAMPLE_RATE)]),
}

files = pd.read_csv(ROOT / "features" / "emotion" / "urduser_files.csv")
files = files[(files["status"] == "ok") & (files["actor_id"].isin([1, 6]))
              & (files["emotion"].isin(pe.EMOTIONS))]
pick = pd.concat([files[files["emotion"] == e].sample(n=CLIPS_PER_EMOTION, random_state=0)
                  for e in pe.EMOTIONS])

audios = [(r["emotion"], librosa.load(ROOT / r["file"], sr=SAMPLE_RATE, mono=True)[0])
          for _, r in pick.iterrows()]

for name, change in CONDITIONS.items():
    preds = [pe.predict_emotion(change(y).astype(np.float32))["cnn_emotion"] for _, y in audios]
    true = [t for t, _ in audios]
    acc = np.mean([p == t for p, t in zip(preds, true)]) * 100
    counts = pd.Series(preds).value_counts().to_dict()
    print(f"{name:22s} accuracy {acc:5.1f}%   predicted: {counts}")