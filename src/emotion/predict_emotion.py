# src/emotion/predict_emotion.py
# Takes a voice recording and predicts the emotion with the MLP and the CNN.
# It uses the same functions that were used for training (emotion_features.py).

import io
import sys
from pathlib import Path

# Let Python find emotion_features.py (it lives in this same folder)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import librosa
import joblib
from tensorflow import keras

from emotion_features import (
    SAMPLE_RATE, prepare_audio, split_windows, window_features,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "emotion"

# Same order as in training (see urduser_cnn_4.json)
EMOTIONS = ["angry", "happy", "neutral", "sad"]

MIN_SECONDS = 1.0     # shorter recordings are rejected
MAX_SECONDS = 60.0    # only the first 60 seconds are analysed (keeps the app fast)


class EmotionAudioError(Exception):
    """A problem with the audio file that the user should be told about."""


_models = {}


def _load_models():
    """Loads the models only once, then reuses them."""
    if not _models:
        _models["cnn"] = keras.models.load_model(MODEL_DIR / "urduser_cnn_4_noise.keras")
        _models["mlp"] = keras.models.load_model(MODEL_DIR / "urduser_mlp_4_noise.keras")
        _models["scaler"] = joblib.load(MODEL_DIR / "urduser_mlp_4_noise_scaler.joblib")
    return _models


def load_voice(file_bytes):
    """Reads the file, makes it mono 16 kHz. Returns (audio, duration in seconds)."""
    try:
        y, _ = librosa.load(io.BytesIO(file_bytes), sr=SAMPLE_RATE, mono=True,
                            duration=MAX_SECONDS)
    except Exception:
        raise EmotionAudioError("This file could not be read. Please upload a WAV or MP3 voice recording.")
    duration = len(y) / SAMPLE_RATE
    if duration < MIN_SECONDS:
        raise EmotionAudioError("The recording is too short. Please use at least 1 second of speech.")
    if np.max(np.abs(y)) < 1e-4:
        raise EmotionAudioError("The recording looks silent. Please try another file.")
    return y, duration


def predict_emotion(y):
    """y = audio at 16 kHz. Returns a dictionary with the results of both models."""
    models = _load_models()

    windows = split_windows(prepare_audio(y))
    vectors, mels = [], []
    for w in windows:
        vector, mel = window_features(w)
        vectors.append(vector)
        mels.append(mel)

    vectors = np.array(vectors, dtype=np.float32)                       # (n, 86)
    mels = np.array(mels, dtype=np.float32)[..., np.newaxis]            # (n, 64, 188, 1)

    cnn_all = models["cnn"].predict(mels, verbose=0)                    # (n, 4)
    mlp_all = models["mlp"].predict(models["scaler"].transform(vectors), verbose=0)

    cnn_probs = cnn_all.mean(axis=0)     # average of all 3-second pieces
    mlp_probs = mlp_all.mean(axis=0)

    return {
        "emotions": EMOTIONS,
        "num_windows": len(windows),
        "cnn_emotion": EMOTIONS[int(cnn_probs.argmax())],
        "cnn_probs": cnn_probs,
        "mlp_emotion": EMOTIONS[int(mlp_probs.argmax())],
        "mlp_probs": mlp_probs,
        "cnn_per_window": cnn_all,       # useful later to show emotion over time
    }


# Quick test from the terminal:  python src/emotion/predict_emotion.py "path\to\voice.wav"
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/emotion/predict_emotion.py <audio file>")
        sys.exit(1)
    data = Path(sys.argv[1]).read_bytes()
    audio, secs = load_voice(data)
    out = predict_emotion(audio)
    print(f"Duration: {secs:.1f} s, pieces analysed: {out['num_windows']}")
    for name in ("cnn", "mlp"):
        print(f"\n{name.upper()} -> {out[name + '_emotion'].upper()}")
        for emo, p in zip(EMOTIONS, out[name + "_probs"]):
            print(f"   {emo:8s} {p * 100:5.1f}%")