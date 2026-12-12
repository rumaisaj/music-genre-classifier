# src/emotion/prepare_urdu.py
# Step 2 of the emotion feature: reads the Urdu emotion dataset, makes a list of all
# the files (emotion, speaker, gender, duration) and prints a summary.

import re
from pathlib import Path

import pandas as pd
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "urdu_emotion"
OUT_DIR = BASE_DIR / "features" / "emotion"
OUT_CSV = OUT_DIR / "urdu_files.csv"

EMOTIONS = {"A": "angry", "H": "happy", "N": "neutral", "S": "sad"}

# File names look like SM1_F01_A12 (speaker, file number, emotion + number)
NAME_PATTERN = re.compile(r"^S([MF])(\d+)_F(\d+)_([AHNS])(\d+)$", re.IGNORECASE)


def main():
    wav_files = sorted(DATA_DIR.rglob("*.wav"))
    print("WAV files found:", len(wav_files))
    if not wav_files:
        print("No audio found. Check that the dataset is inside:", DATA_DIR)
        return

    folders = sorted({str(f.parent.relative_to(BASE_DIR)) for f in wav_files})
    print("Audio folder(s):", folders)

    rows, unmatched = [], []
    for path in wav_files:
        match = NAME_PATTERN.match(path.stem)
        if match is None:
            unmatched.append(path.name)
            continue

        gender, speaker_no, _file_no, emotion_letter, _emotion_no = match.groups()
        try:
            info = sf.info(str(path))
            duration = info.frames / info.samplerate
            sample_rate = info.samplerate
            channels = info.channels
            status = "ok"
        except Exception:
            duration, sample_rate, channels, status = 0.0, 0, 0, "unreadable"

        rows.append({
            "file": str(path.relative_to(BASE_DIR)),
            "speaker": f"S{gender.upper()}{speaker_no}",
            "gender": gender.upper(),
            "emotion": EMOTIONS[emotion_letter.upper()],
            "duration": round(duration, 2),
            "sample_rate": sample_rate,
            "channels": channels,
            "status": status,
        })

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # ---------- Summary ----------
    print("\n===== SUMMARY =====")
    print("Files with a correct name :", len(df))
    print("Files with a strange name :", len(unmatched))
    if unmatched:
        print("  Examples:", unmatched[:10])
    print("Readable files            :", (df["status"] == "ok").sum())
    print("Unreadable files          :", (df["status"] != "ok").sum())

    print("\nFiles per emotion:")
    print(df["emotion"].value_counts().to_string())

    print("\nSpeakers:", df["speaker"].nunique())
    print("Speakers per gender:")
    print(df.groupby("gender")["speaker"].nunique().to_string())
    per_speaker = df["speaker"].value_counts()
    print(f"Files per speaker: smallest {per_speaker.min()}, biggest {per_speaker.max()}")

    print("\nDuration in seconds:")
    print(df["duration"].describe().round(2).to_string())
    print("Clips shorter than 1 second:", (df["duration"] < 1.0).sum())

    print("\nSample rates:")
    print(df["sample_rate"].value_counts().to_string())
    print("Channels (1 = mono, 2 = stereo):")
    print(df["channels"].value_counts().to_string())

    print("\nSaved to:", OUT_CSV)


if __name__ == "__main__":
    main()