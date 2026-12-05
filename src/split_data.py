# src/split_data.py
# Splits the good tracks into train / validation / test sets (by track).

import pandas as pd
from sklearn.model_selection import train_test_split

import config


def main():
    df = pd.read_csv(config.TRACKS_CSV)

    # Keep only good files
    df = df[df["status"] == "ok"].reset_index(drop=True)
    print("Good tracks:", len(df))

    # Step 1: 70% train, 30% temporary (stratify = equal genre share)
    train_df, temp_df = train_test_split(
        df,
        test_size=config.VAL_SIZE + config.TEST_SIZE,
        stratify=df["genre"],
        random_state=config.RANDOM_SEED,
    )

    # Step 2: split the 30% into half validation, half test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=config.TEST_SIZE / (config.VAL_SIZE + config.TEST_SIZE),
        stratify=temp_df["genre"],
        random_state=config.RANDOM_SEED,
    )

    # Add a "split" column and save
    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    all_df = pd.concat([train_df, val_df, test_df]).sort_values("track_id")
    out_path = config.FEATURES_DIR / "splits.csv"
    all_df.to_csv(out_path, index=False)

    # ---------- Summary ----------
    print("\nTracks per split:")
    print(all_df["split"].value_counts())

    print("\nTracks per genre in each split:")
    print(pd.crosstab(all_df["genre"], all_df["split"]))

    # Safety check: no track should be in two splits
    assert all_df["track_id"].is_unique, "ERROR: a track is in more than one split!"
    print("\nCheck passed: no track appears in two splits.")
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()