# src/evaluate_yamnet.py
# Run once after train_yamnet.py: python src/evaluate_yamnet.py

import json

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import config
from yamnet_model import YAMNET_PATH, yamnet_features


def main():
    model = joblib.load(YAMNET_PATH)["model"]
    df = pd.read_csv(config.FEATURES_DIR / "splits.csv")
    true, pred, hits = [], [], []
    for _, row in df[df["split"] == "test"].iterrows():
        y, _ = librosa.load(str(config.BASE_DIR / row["path"]), sr=config.SAMPLE_RATE)
        probs = model.predict_proba(yamnet_features(y))
        label = config.GENRES.index(row["genre"])
        true.append(label)
        pred.append(int(probs.mean(axis=0).argmax()))
        hits.extend(probs.argmax(axis=1) == label)

    accuracy = float(np.mean(np.array(true) == np.array(pred)))
    cm = confusion_matrix(true, pred, labels=range(len(config.GENRES)))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / "yamnet_results.json", "w") as f:
        json.dump({"model": "YAMNet", "segment_accuracy": float(np.mean(hits)),
                   "track_accuracy": accuracy, "confusion_matrix": cm.tolist(),
                   "genres": config.GENRES}, f, indent=2)
    print(f"YAMNet track accuracy: {accuracy * 100:.2f}%  (saved)")


if __name__ == "__main__":
    main()
