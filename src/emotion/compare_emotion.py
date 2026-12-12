# src/emotion/compare_emotion.py
# Reads the saved results of all emotion experiments and prints them in one table.

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results" / "emotion"
EXPECTED = ["urduser_mlp_4", "urduser_cnn_4", "urduser_mlp_7", "urduser_cnn_7"]


def main():
    rows, recalls = [], {}
    for tag in EXPECTED:
        path = RESULTS / f"{tag}.json"
        if not path.exists():
            parts = tag.split("_")
            print(f"MISSING: {tag}  -> run:  python src/emotion/train_emotion.py {parts[1]} {parts[2]}")
            continue
        with open(path) as f:
            r = json.load(f)

        h = r["history"]
        chance = 100 / len(r["emotions"])
        rows.append({
            "experiment": f"{r['model']} {len(r['emotions'])} emotions",
            "chance %": round(chance, 1),
            "val %": round(r["best_val_accuracy"] * 100, 1),
            "window %": round(r["window_accuracy"] * 100, 1),
            "clip %": round(r["clip_accuracy"] * 100, 1),
            "macro F1 %": round(r["macro_f1"] * 100, 1),
            "epochs": len(h["accuracy"]),
            "last train %": round(h["accuracy"][-1] * 100, 1),
        })
        recalls[f"{r['model']}-{len(r['emotions'])}"] = {
            e: round(r["report"][e]["recall"] * 100, 1) for e in r["emotions"]}

    if not rows:
        print("No results found in", RESULTS)
        return

    print("\n===== ALL EXPERIMENTS (test = unseen actors 1 and 6) =====")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n===== RECALL OF EVERY EMOTION (clip level, %) =====")
    print(pd.DataFrame(recalls).fillna("-").to_string())
    print("\nval = best validation accuracy | window = every 3-second piece | "
          "clip = pieces of one clip averaged | last train = accuracy on training data")


if __name__ == "__main__":
    main()