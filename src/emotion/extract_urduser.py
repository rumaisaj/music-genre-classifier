# src/emotion/extract_urduser.py
# Step 4 of the emotion feature: turns every UrduSER clip into features and saves them.

from pathlib import Path

import numpy as np
import pandas as pd
import librosa

from emotion_features import (SAMPLE_RATE, ALL_EMOTIONS, prepare_audio,
                              split_windows, window_features)

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "features" / "emotion"
IN_CSV = OUT_DIR / "urduser_splits.csv"


def main():
    if not IN_CSV.exists():
        print("Split file not found:", IN_CSV)
        print("Please run Step 3 first:  python src/emotion/split_urduser.py")
        return

    df = pd.read_csv(IN_CSV)

    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].reset_index(drop=True)
        print(f"\nProcessing {split}: {len(part)} clips")

        vectors, mels, labels, clips, actors = [], [], [], [], []
        skipped = 0
        for i, row in part.iterrows():
            try:
                y, _ = librosa.load(str(BASE_DIR / row["file"]), sr=SAMPLE_RATE, mono=True)
                y = prepare_audio(y)
                windows = split_windows(y)
            except Exception:
                skipped += 1
                continue

            for window in windows:
                vector, mel_image = window_features(window)
                vectors.append(vector)
                mels.append(mel_image)
                labels.append(ALL_EMOTIONS.index(row["emotion"]))
                clips.append(row["stem"])
                actors.append(int(row["actor_id"]))

            if (i + 1) % 300 == 0:
                print(f"  done {i + 1} / {len(part)} clips")

        vectors = np.array(vectors)
        mels = np.array(mels)
        labels = np.array(labels)

        np.save(OUT_DIR / f"urduser_{split}_vec.npy", vectors)
        np.save(OUT_DIR / f"urduser_{split}_mel.npy", mels)
        np.save(OUT_DIR / f"urduser_{split}_labels.npy", labels)
        np.save(OUT_DIR / f"urduser_{split}_clips.npy", np.array(clips))
        np.save(OUT_DIR / f"urduser_{split}_actors.npy", np.array(actors))

        print(f"  Saved {split}: {len(labels)} windows from {len(part) - skipped} clips "
              f"(skipped {skipped})")
        print(f"  Vector shape: {vectors.shape} | Mel shape: {mels.shape}")
        print(f"  Any NaN in the numbers: {bool(np.isnan(vectors).any())}")
        counts = np.bincount(labels, minlength=len(ALL_EMOTIONS))
        print("  Windows per emotion:",
              {name: int(c) for name, c in zip(ALL_EMOTIONS, counts)})

    print("\nAll features saved in:", OUT_DIR)


if __name__ == "__main__":
    main()