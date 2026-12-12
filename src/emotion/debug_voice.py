# src/emotion/debug_voice.py
# Usage:
#   python src/emotion/debug_voice.py                 -> sanity test on dataset clips (speakers 1 and 6)
#   python src/emotion/debug_voice.py file1 file2 ... -> detailed test of your own recordings

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import librosa
import joblib
from tensorflow import keras

from emotion_features import SAMPLE_RATE, prepare_audio, split_windows, window_features

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "emotion"
EMOTIONS = ["angry", "happy", "neutral", "sad"]

old = keras.models.load_model(MODELS / "urduser_cnn_4.keras")
new = keras.models.load_model(MODELS / "urduser_cnn_4_noise.keras")
mlp = keras.models.load_model(MODELS / "urduser_mlp_4.keras")
scaler = joblib.load(MODELS / "urduser_mlp_4_scaler.joblib")


def run(y):
    windows = split_windows(prepare_audio(y))
    feats = [window_features(w) for w in windows]
    mels = np.array([f[1] for f in feats], dtype=np.float32)[..., np.newaxis]
    vecs = np.array([f[0] for f in feats], dtype=np.float32)
    return (old.predict(mels, verbose=0), new.predict(mels, verbose=0),
            mlp.predict(scaler.transform(vecs), verbose=0))


def show(p):
    return " ".join(f"{e[:3]}={v * 100:4.0f}%" for e, v in zip(EMOTIONS, p))


def estimate_snr(y):
    """Rough idea of how noisy the recording is (loud parts vs quiet parts)."""
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0] + 1e-9
    return 20 * np.log10(np.percentile(rms, 90) / np.percentile(rms, 10))


def detail(path):
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=60)
    o, n, m = run(y)
    print(f"\n=== {Path(path).name} ===")
    print(f"duration {len(y) / SAMPLE_RATE:.1f}s | peak {np.abs(y).max():.3f} | "
          f"loud-vs-quiet gap {estimate_snr(y):.0f} dB (low = noisy) | pieces {len(o)}")
    print("OLD CNN :", EMOTIONS[int(o.mean(0).argmax())].upper(), "|", show(o.mean(0)))
    print("NEW CNN :", EMOTIONS[int(n.mean(0).argmax())].upper(), "|", show(n.mean(0)))
    print("MLP     :", EMOTIONS[int(m.mean(0).argmax())].upper(), "|", show(m.mean(0)))
    print("NEW CNN per 3-second piece:", [EMOTIONS[i] for i in n.argmax(1)])


def dataset_test():
    files = pd.read_csv(ROOT / "features" / "emotion" / "urduser_files.csv")
    files = files[(files["status"] == "ok") & (files["actor_id"].isin([1, 6]))
                  & (files["emotion"].isin(EMOTIONS))]
    print("Dataset clips of unseen speakers (NEW CNN):")
    for e in EMOTIONS:
        for _, r in files[files["emotion"] == e].sample(n=4, random_state=1).iterrows():
            y, _ = librosa.load(ROOT / r["file"], sr=SAMPLE_RATE, mono=True)
            _, n, _ = run(y)
            p = n.mean(0)
            print(f"true={e:8s} pred={EMOTIONS[int(p.argmax())]:8s} {show(p)}   {Path(r['file']).name}")


if len(sys.argv) > 1:
    for f in sys.argv[1:]:
        detail(f)
else:
    dataset_test()