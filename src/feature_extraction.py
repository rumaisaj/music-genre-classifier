# src/feature_extraction.py
# Cuts every track into 3-second segments and converts them to
# MFCC features (for MLP) and Mel Spectrograms (for CNN).
# The helper functions here are reused later by predict.py.

import numpy as np
import pandas as pd
import librosa

import config


def segment_audio(y):
    """Cut audio into overlapping 3-second pieces."""
    seg_len = int(config.SEGMENT_SECONDS * config.SAMPLE_RATE)
    hop = int(seg_len * (1 - config.SEGMENT_OVERLAP))

    # If audio is slightly shorter than one segment, pad it with silence
    if len(y) < seg_len:
        y = np.pad(y, (0, seg_len - len(y)))

    segments = []
    for start in range(0, len(y) - seg_len + 1, hop):
        segments.append(y[start:start + seg_len])
    return segments


def extract_features(segment):
    """Turn one segment into (mfcc_vector, mel_image)."""
    # Mel Spectrogram in decibels (values between -80 and 0)
    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=config.SAMPLE_RATE,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # MFCC: take the mean and standard deviation over time -> 40 numbers
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=config.N_MFCC)
    mfcc_vector = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

    # Scale the Mel image to the range 0 to 1 for the CNN
    mel_image = (log_mel + 80.0) / 80.0

    return mfcc_vector.astype(np.float32), mel_image.astype(np.float16)


def main():
    df = pd.read_csv(config.FEATURES_DIR / "splits.csv")

    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split].reset_index(drop=True)
        print(f"\nProcessing {split} set: {len(split_df)} tracks")

        mfcc_list, mel_list, label_list, id_list = [], [], [], []

        for i, row in split_df.iterrows():
            audio_path = config.BASE_DIR / row["path"]
            y, _ = librosa.load(str(audio_path), sr=config.SAMPLE_RATE, mono=True)

            label = config.GENRES.index(row["genre"])

            for segment in segment_audio(y):
                mfcc_vec, mel_img = extract_features(segment)
                mfcc_list.append(mfcc_vec)
                mel_list.append(mel_img)
                label_list.append(label)
                id_list.append(row["track_id"])

            if (i + 1) % 100 == 0:
                print(f"  done {i + 1} / {len(split_df)} tracks")

        # Convert lists to arrays and save
        np.save(config.FEATURES_DIR / f"{split}_mfcc.npy", np.array(mfcc_list))
        np.save(config.FEATURES_DIR / f"{split}_mel.npy", np.array(mel_list))
        np.save(config.FEATURES_DIR / f"{split}_labels.npy", np.array(label_list))
        np.save(config.FEATURES_DIR / f"{split}_track_ids.npy", np.array(id_list))

        print(f"  Saved {split}: {len(label_list)} segments")
        print(f"  MFCC shape: {np.array(mfcc_list).shape}")
        print(f"  Mel shape : {np.array(mel_list).shape}")

    print("\nAll features saved in the 'features' folder.")


if __name__ == "__main__":
    main()