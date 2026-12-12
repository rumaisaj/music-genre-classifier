# src/emotion/check_pipeline.py
# Tests predict_emotion.py on clips of the unseen test speakers (1 and 6).
# If the accuracy is close to the saved results, the prediction code is correct.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import librosa

import predict_emotion as pe
from emotion_features import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[2]
CLIPS_PER_EMOTION = 40          # 160 clips in total (about 2-4 minutes)

files = pd.read_csv(ROOT / "features" / "emotion" / "urduser_files.csv")
files = files[(files["status"] == "ok")
              & (files["actor_id"].isin([1, 6]))
              & (files["emotion"].isin(pe.EMOTIONS))]

rng = np.random.RandomState(0)
rows = []
for emotion in pe.EMOTIONS:
    part = files[files["emotion"] == emotion]
    pick = part.sample(n=min(CLIPS_PER_EMOTION, len(part)), random_state=0)
    rows.append(pick)
pick = pd.concat(rows)

results = []
for i, (_, row) in enumerate(pick.iterrows(), start=1):
    y, _ = librosa.load(ROOT / row["file"], sr=SAMPLE_RATE, mono=True)
    out = pe.predict_emotion(y)
    results.append((row["emotion"], out["cnn_emotion"], out["mlp_emotion"]))
    if i % 20 == 0:
        print(f"{i}/{len(pick)} clips done")

df = pd.DataFrame(results, columns=["true", "cnn", "mlp"])
print("\nCNN accuracy:", round((df["true"] == df["cnn"]).mean() * 100, 1), "%   (saved result: 62.7%)")
print("MLP accuracy:", round((df["true"] == df["mlp"]).mean() * 100, 1), "%   (saved result: 53.5%)")
print("\nCNN confusion table (rows = true emotion, columns = predicted):")
print(pd.crosstab(df["true"], df["cnn"]).to_string())