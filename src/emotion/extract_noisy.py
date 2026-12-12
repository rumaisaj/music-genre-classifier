# src/emotion/extract_noisy.py
# Makes noisy copies of the TRAINING clips only and saves their features.
# Validation and test clips are never touched, so the results stay honest.

from pathlib import Path

import numpy as np
import pandas as pd
import librosa

from emotion_features import (SAMPLE_RATE, ALL_EMOTIONS, prepare_audio,
                              split_windows, window_features)

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "features" / "emotion"
IN_CSV = OUT_DIR / "urduser_splits.csv"

COPIES_PER_CLIP = 2          # noisy copies made from every training clip
SNR_MIN, SNR_MAX = 5, 30     # noise level range in dB (5 = very noisy, 30 = light)

rng = np.random.RandomState(42)


def make_noise(length):
    """Half of the time: hiss (white noise). Otherwise: low rumble (like a fan)."""
    noise = rng.randn(length)
    if rng.rand() < 0.5:
        return noise
    kernel = np.ones(32) / 32            # smoothing keeps only the low sounds
    return np.convolve(noise, kernel, mode="same")


def add_noise(y):
    snr_db = rng.uniform(SNR_MIN, SNR_MAX)
    noise = make_noise(len(y))
    noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-9)       # make its power 1
    signal_rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y + noise * signal_rms / (10 ** (snr_db / 20))


def main():
    if not IN_CSV.exists():
        print("Split file not found:", IN_CSV)
        return

    df = pd.read_csv(IN_CSV)
    part = df[df["split"] == "train"].reset_index(drop=True)
    print(f"Making {COPIES_PER_CLIP} noisy copies of {len(part)} training clips...")

    vectors, mels, labels, clips, actors = [], [], [], [], []
    skipped = 0
    for i, row in part.iterrows():
        try:
            y, _ = librosa.load(str(BASE_DIR / row["file"]), sr=SAMPLE_RATE, mono=True)
        except Exception:
            skipped += 1
            continue

        for _ in range(COPIES_PER_CLIP):
            noisy = add_noise(y).astype(np.float32)
            windows = split_windows(prepare_audio(noisy))
            for window in windows:
                vector, mel_image = window_features(window)
                vectors.append(vector)
                mels.append(mel_image)
                labels.append(ALL_EMOTIONS.index(row["emotion"]))
                clips.append(row["stem"])
                actors.append(int(row["actor_id"]))

        if (i + 1) % 200 == 0:
            print(f"  done {i + 1} / {len(part)} clips")

    vectors = np.array(vectors)
    mels = np.array(mels)
    labels = np.array(labels)

    np.save(OUT_DIR / "urduser_train_noisy_vec.npy", vectors)
    np.save(OUT_DIR / "urduser_train_noisy_mel.npy", mels)
    np.save(OUT_DIR / "urduser_train_noisy_labels.npy", labels)
    np.save(OUT_DIR / "urduser_train_noisy_clips.npy", np.array(clips))
    np.save(OUT_DIR / "urduser_train_noisy_actors.npy", np.array(actors))

    print(f"\nSaved {len(labels)} noisy windows (skipped {skipped} clips)")
    print("Vector shape:", vectors.shape, "| Mel shape:", mels.shape)
    print("Any NaN in the numbers:", bool(np.isnan(vectors).any()))
    counts = np.bincount(labels, minlength=len(ALL_EMOTIONS))
    print("Windows per emotion:", {n: int(c) for n, c in zip(ALL_EMOTIONS, counts)})
    print("Test speakers in this file (must be empty):",
          sorted(set(np.unique(np.array(actors))) & {1, 6}))


if __name__ == "__main__":
    main()