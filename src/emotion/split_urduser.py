# src/emotion/split_urduser.py
# Step 3 of the emotion feature: splits UrduSER into train / validation / test BY ACTOR.
# The 10 actors form 5 pairs (one man + one woman). One pair is the test set, one pair is
# the validation set and the other 3 pairs are for training.

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
IN_CSV = BASE_DIR / "features" / "emotion" / "urduser_files.csv"
OUT_CSV = BASE_DIR / "features" / "emotion" / "urduser_splits.csv"

TEST_PAIR = 0          # actors 1 and 6
VAL_PAIR = 1           # actors 2 and 7


def assign(pair):
    if pair == TEST_PAIR:
        return "test"
    if pair == VAL_PAIR:
        return "val"
    return "train"


def main():
    if not IN_CSV.exists():
        print("File list not found:", IN_CSV)
        print("Please run Step 2b first:  python src/emotion/prepare_urduser.py")
        return

    df = pd.read_csv(IN_CSV)
    df = df[df["status"] == "ok"].reset_index(drop=True)
    print("Readable clips:", len(df), "| actors:", df["actor_id"].nunique())

    # actors 1&6 -> pair 0, 2&7 -> pair 1, 3&8 -> pair 2, 4&9 -> pair 3, 5&10 -> pair 4
    df["pair"] = (df["actor_id"] - 1) % 5
    df["split"] = df["pair"].map(assign)

    df.to_csv(OUT_CSV, index=False)

    # ---------- Checks and summary ----------
    sets = {s: set(df[df["split"] == s]["actor_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "ERROR: an actor is in more than one split!"
    print("\nCheck passed: no actor appears in two splits.")

    print("\nActors in every split (and their gender):")
    for name, actors in sets.items():
        gender = df[df["actor_id"].isin(actors)].groupby("actor_id")["gender"].first()
        print(f"  {name:<5}", {int(a): g for a, g in gender.items()})

    print("\nClips per split:")
    print(df["split"].value_counts().to_string())

    print("\nClips per emotion in each split:")
    print(pd.crosstab(df["emotion"], df["split"])[["train", "val", "test"]].to_string())

    print("\nClips shorter than 1 second per split:")
    print(df[df["duration"] < 1.0]["split"].value_counts().to_string())

    print("\nSaved to:", OUT_CSV)


if __name__ == "__main__":
    main()