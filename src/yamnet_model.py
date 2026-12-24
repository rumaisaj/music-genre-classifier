# src/yamnet_model.py
# Third model: YAMNet (pretrained) features + a small classifier.

from functools import lru_cache

import librosa
import numpy as np

import config

YAMNET_PATH = config.MODELS_DIR / "yamnet_model.joblib"


@lru_cache(maxsize=1)
def load_yamnet():
    import tensorflow_hub as hub
    return hub.load("https://tfhub.dev/google/yamnet/1")


def yamnet_features(y):
    """One feature row for every ~10 seconds of audio."""
    audio = librosa.resample(y, orig_sr=config.SAMPLE_RATE, target_sr=16000)
    _, embeddings, _ = load_yamnet()(audio.astype(np.float32))
    embeddings = embeddings.numpy()
    parts = max(1, round(len(embeddings) / 20))
    return np.array([p.mean(axis=0) for p in np.array_split(embeddings, parts)])
