# src/compare_models.py
# Compares MLP and CNN results and saves a bar chart.

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save plots without opening windows
import matplotlib.pyplot as plt

import config


def load_results(name):
    path = config.RESULTS_DIR / f"{name}_results.json"
    with open(path) as f:
        return json.load(f)


def main():
    mlp = load_results("mlp")
    cnn = load_results("cnn")

    # ---------- Print the numbers ----------
    print("===== MODEL COMPARISON (test set) =====")
    print(f"{'Model':<6} {'Segment accuracy':>18} {'Track accuracy':>16}")
    for r in (mlp, cnn):
        print(f"{r['model']:<6} {r['segment_accuracy'] * 100:>17.2f}% "
              f"{r['track_accuracy'] * 100:>15.2f}%")

    better = "CNN" if cnn["track_accuracy"] > mlp["track_accuracy"] else "MLP"
    print(f"\nBetter model (track level): {better}")

    # ---------- Draw the bar chart ----------
    labels = ["Segment level", "Track level"]
    mlp_scores = [mlp["segment_accuracy"] * 100, mlp["track_accuracy"] * 100]
    cnn_scores = [cnn["segment_accuracy"] * 100, cnn["track_accuracy"] * 100]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width / 2, mlp_scores, width, label="MLP")
    bars2 = ax.bar(x + width / 2, cnn_scores, width, label="CNN")

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{bar.get_height():.1f}%", ha="center")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MLP vs CNN: Test Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.legend()
    plt.tight_layout()

    out_path = config.RESULTS_DIR / "model_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()