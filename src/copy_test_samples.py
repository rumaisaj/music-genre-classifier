# src/copy_test_samples.py
# Copies one unseen TEST track per genre into the "test_audio" folder.

import shutil
import pandas as pd

import config

df = pd.read_csv(config.FEATURES_DIR / "splits.csv")
test_df = df[df["split"] == "test"]

out_folder = config.BASE_DIR / "test_audio"
out_folder.mkdir(exist_ok=True)

for genre in config.GENRES:
    row = test_df[test_df["genre"] == genre].iloc[0]
    source = config.BASE_DIR / row["path"]
    shutil.copy(source, out_folder / f"{row['track_id']}.wav")
    print("Copied:", row["track_id"])

print("\nDone. Files are in the 'test_audio' folder.")