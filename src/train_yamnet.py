# src/train_yamnet.py
# Run: python src/train_yamnet.py
# Old songs: features/splits.csv      New songs: new_songs/<genre>/*.mp3 or *.wav

import random

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from predict import predict_genre
from yamnet_model import YAMNET_PATH, yamnet_features


def list_songs():
    """Returns (path, genre_number, split, source) for every song."""
    songs = [(config.BASE_DIR / r["path"], config.GENRES.index(r["genre"]), r["split"], "old")
             for _, r in pd.read_csv(config.FEATURES_DIR / "splits.csv").iterrows()]
    rng = random.Random(config.RANDOM_SEED)
    for label, genre in enumerate(config.GENRES):
        files = sorted(p for p in (config.BASE_DIR / "new_songs" / genre).glob("*")
                       if p.suffix.lower() in (".mp3", ".wav"))
        rng.shuffle(files)
        k = max(1, round(len(files) * 0.2)) if len(files) >= 3 else 0
        for i, path in enumerate(files):
            split = "test" if i < k else "val" if i < 2 * k else "train"
            songs.append((path, label, split, "new"))
    return songs


def main():
    data = []
    for n, (path, label, split, source) in enumerate(list_songs(), 1):
        try:
            y, _ = librosa.load(str(path), sr=config.SAMPLE_RATE, mono=True)
            row = {"label": label, "split": split, "source": source,
                   "x": yamnet_features(y)}
            if split != "train":
                base = predict_genre(y)
                row["cnn"], row["mlp"] = base["cnn_probs"], base["mlp_probs"]
            data.append(row)
        except Exception as error:
            print("Skipped:", path.name, error)
        if n % 50 == 0:
            print("done", n)

    train = [d for d in data if d["split"] == "train"]
    X = np.vstack([d["x"] for d in train])
    labels = np.concatenate([[d["label"]] * len(d["x"]) for d in train])
    # new songs count 3 times more, because they are what we want to improve
    weights = np.concatenate([[3 if d["source"] == "new" else 1] * len(d["x"]) for d in train])

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
    model.fit(X, labels, logisticregression__sample_weight=weights)

    for d in data:
        if d["split"] != "train":
            d["yamnet"] = model.predict_proba(d["x"]).mean(axis=0)

    def mix(d, w):
        return w * d["yamnet"] + (1 - w) * (d["cnn"] + d["mlp"]) / 2

    sources = sorted({d["source"] for d in data})

    def accuracy(split, source, probs):
        rows = [d for d in data if d["split"] == split and d["source"] == source]
        return np.mean([probs(d).argmax() == d["label"] for d in rows]) if rows else None

    def val_score(w):
        scores = [accuracy("val", s, lambda d: mix(d, w)) for s in sources]
        return np.mean([s for s in scores if s is not None])

    best = float(max(np.linspace(0, 1, 11), key=val_score))

    print("\nTEST ACCURACY")
    for source in sources:
        print(f"-- {source} songs --")
        for name, probs in [("CNN", lambda d: d["cnn"]), ("MLP", lambda d: d["mlp"]),
                            ("YAMNet", lambda d: d["yamnet"]),
                            ("Ensemble", lambda d: mix(d, best))]:
            score = accuracy("test", source, probs)
            if score is not None:
                print(f"{name:<9} {score * 100:.1f}%")

    joblib.dump({"model": model, "weight": best}, YAMNET_PATH)
    print("\nYAMNet weight:", round(best, 1), "| saved:", YAMNET_PATH)


if __name__ == "__main__":
    main()
