# src/data_prep.py
# Checks every audio file, finds broken ones, and saves a clean track list.

import soundfile as sf
import pandas as pd

import config


def check_audio_file(path):
    """Try to read one audio file. Returns (duration, status)."""
    try:
        data, sr = sf.read(str(path))
        duration = len(data) / sr
        if duration < config.MIN_DURATION:
            return duration, "too_short"
        return duration, "ok"
    except Exception as error:
        return 0.0, "corrupted"


def main():
    config.FEATURES_DIR.mkdir(exist_ok=True)
    rows = []

    for genre in config.GENRES:
        genre_folder = config.DATASET_DIR / genre
        if not genre_folder.exists():
            print(f"WARNING: folder not found -> {genre_folder}")
            continue

        for wav_file in sorted(genre_folder.glob("*.wav")):
            duration, status = check_audio_file(wav_file)
            rows.append({
                "track_id": wav_file.stem,
                "genre": genre,
                "path": str(wav_file.relative_to(config.BASE_DIR)),
                "duration": round(duration, 2),
                "status": status,
            })
        print(f"Checked: {genre}")

    df = pd.DataFrame(rows)
    df.to_csv(config.TRACKS_CSV, index=False)

    # ---------- Summary ----------
    print("\n===== SUMMARY =====")
    print("Total files found :", len(df))
    print("Good files (ok)   :", (df["status"] == "ok").sum())
    print("Bad files         :", (df["status"] != "ok").sum())

    bad = df[df["status"] != "ok"]
    if len(bad) > 0:
        print("\nBad files list:")
        print(bad[["track_id", "status"]].to_string(index=False))

    print("\nGood files per genre:")
    print(df[df["status"] == "ok"]["genre"].value_counts().sort_index())
    print("\nSaved to:", config.TRACKS_CSV)


if __name__ == "__main__":
    main()