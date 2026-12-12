# src/emotion/prepare_urduser.py
# Step 2b of the emotion feature: reads the UrduSER dataset (audio folders + Excel sheet),
# joins them, checks the data and saves a clean file list.
# It never prints or saves the actors' names.

from pathlib import Path

import pandas as pd
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "dataset" / "urdu_emotion"
OUT_DIR = BASE_DIR / "features" / "emotion"
OUT_CSV = OUT_DIR / "urduser_files.csv"

EMOTIONS = ["angry", "boredom", "disgust", "fear", "happy", "neutral", "sad"]
EXCEL_COLUMNS = ["transcript", "emotion_ur", "gender_ur", "actor_name", "actor_id",
                 "bit_format", "sample_rate_text", "format", "duration_sec",
                 "file_stem", "serial"]
HEADER_TEXT = "فائل کا نام"                       # the "file name" column header
GENDER = {"مرد": "M", "عورت": "F"}                 # male, female


def read_excel(xlsx_path):
    try:
        raw = pd.read_excel(xlsx_path, header=None, dtype=str)
    except ImportError:
        print("The package openpyxl is missing. Run:  pip install openpyxl")
        return None

    header_row = None
    for i in range(min(10, len(raw))):
        if raw.iloc[i].astype(str).str.strip().eq(HEADER_TEXT).any():
            header_row = i
            break
    if header_row is None or raw.shape[1] < len(EXCEL_COLUMNS):
        print("The Excel sheet has a different layout than expected.")
        print("Shape:", raw.shape)
        return None

    data = raw.iloc[header_row + 1:, :len(EXCEL_COLUMNS)].reset_index(drop=True)
    data.columns = EXCEL_COLUMNS
    data["file_stem"] = data["file_stem"].astype(str).str.strip()
    data = data[data["file_stem"].notna() & (data["file_stem"] != "nan")]
    data["actor_id"] = pd.to_numeric(data["actor_id"], errors="coerce").astype("Int64")
    data["gender"] = data["gender_ur"].astype(str).str.strip().map(GENDER)
    return data


def main():
    matches = list(DATA_DIR.rglob("UrduSER_Description.xlsx"))
    if not matches:
        print("UrduSER_Description.xlsx not found inside:", DATA_DIR)
        return
    xlsx_path = matches[0]
    root = xlsx_path.parent
    print("UrduSER folder:", root.relative_to(BASE_DIR))

    # ---------- Audio files (the folder name is the emotion) ----------
    rows = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in (".wav", ".mp3"):
            continue
        emotion = path.parent.name.lower()
        try:
            info = sf.info(str(path))
            duration, sample_rate, channels, status = info.frames / info.samplerate, \
                info.samplerate, info.channels, "ok"
        except Exception:
            duration, sample_rate, channels, status = 0.0, 0, 0, "unreadable"
        rows.append({"file": str(path.relative_to(BASE_DIR)), "stem": path.stem,
                     "emotion": emotion, "duration": round(duration, 2),
                     "sample_rate": sample_rate, "channels": channels, "status": status})
    audio = pd.DataFrame(rows)
    print("Audio files found:", len(audio))
    if audio.empty:
        return

    # ---------- Excel sheet ----------
    sheet = read_excel(xlsx_path)
    if sheet is None:
        return
    print("Rows in the Excel sheet:", len(sheet))

    df = audio.merge(sheet[["file_stem", "emotion_ur", "gender", "actor_id"]],
                     left_on="stem", right_on="file_stem", how="left")

    # ---------- Checks ----------
    print("\n===== CHECKS =====")
    print("Audio files without an Excel row :", int(df["actor_id"].isna().sum()))
    print("Excel rows without an audio file :", len(set(sheet["file_stem"]) - set(audio["stem"])))
    print("Duplicate file names (audio)     :", int(audio["stem"].duplicated().sum()))
    print("Unreadable audio files           :", int((audio["status"] != "ok").sum()))
    print("Unknown folder names             :", sorted(set(audio["emotion"]) - set(EMOTIONS)))
    print("Files with unknown gender        :", int(df["gender"].isna().sum()))

    labels = df.groupby("emotion")["emotion_ur"].nunique()
    same = df.groupby("emotion")["emotion_ur"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
    print("Each folder has exactly 1 emotion label in Excel:", bool((labels <= 1).all()))
    print("The 7 folders have 7 different labels in Excel  :", same.nunique() == len(same))

    # ---------- Summary ----------
    print("\n===== SUMMARY =====")
    print("Files per emotion:")
    print(df["emotion"].value_counts().to_string())

    print("\nActors:", df["actor_id"].nunique())
    actor_gender = df.groupby("actor_id")["gender"].agg(
        lambda s: s.dropna().mode().iat[0] if s.notna().any() else "?")
    print("Gender of every actor:", actor_gender.to_dict())

    print("\nClips per actor and emotion:")
    table = pd.crosstab(df["actor_id"], df["emotion"])
    print(table.to_string())
    print("Smallest cell:", int(table.values.min()), "| biggest cell:", int(table.values.max()))

    print("\nDuration in seconds:")
    print(df["duration"].describe().round(2).to_string())
    print("Clips shorter than 1 second:", int((df["duration"] < 1.0).sum()))
    print("\nSample rates found:")
    print(df["sample_rate"].value_counts().to_string())
    print("Channels (1 = mono, 2 = stereo):")
    print(df["channels"].value_counts().to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["file_stem", "emotion_ur"]).to_csv(OUT_CSV, index=False)
    print("\nSaved to:", OUT_CSV)


if __name__ == "__main__":
    main()