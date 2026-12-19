# src/emotion_performance.py
# Performance of the voice emotion models (4 emotions). It only reads saved results.
# It is never mixed with the genre results, because they are different tasks.

import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import config
from styles import LILAC, ROSE, CARD, TEXT, BAR_GRAY
from extra_styles import section_title, kpi_card

EMO_DIR = config.RESULTS_DIR / "emotion"
CHANCE = 25.0

# (file name, label, color)  MLP = pink family, CNN = gold / cream family
MODELS = [
    ("urduser_mlp_4", "MLP", ROSE),
    ("urduser_mlp_4_noise", "MLP + noise", "#F2B8C6"),
    ("urduser_cnn_4", "CNN", LILAC),
    ("urduser_cnn_4_noise", "CNN + noise", TEXT),
]


def load(tag):
    path = EMO_DIR / f"{tag}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def accuracy_chart(items):
    labels = ["Clip accuracy", "Macro F1"]
    x = np.arange(len(labels))
    width = 0.8 / len(items)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, (label, color, res) in enumerate(items):
        vals = [res["clip_accuracy"] * 100, res["macro_f1"] * 100]
        bars = ax.bar(x + (i - (len(items) - 1) / 2) * width, vals, width, color=color, label=label)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    f"{bar.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
    ax.axhline(CHANCE, color=BAR_GRAY, linestyle="--", linewidth=1)
    ax.text(len(labels) - 0.5, CHANCE + 1.5, "chance 25%", color=BAR_GRAY, ha="right", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Test scores on unseen speakers")
    ax.yaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def recall_chart(items):
    emotions = items[0][2]["emotions"]
    y = np.arange(len(emotions))
    height = 0.8 / len(items)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, (label, color, res) in enumerate(items):
        vals = [res["report"][e]["recall"] * 100 for e in emotions]
        ax.barh(y + (i - (len(items) - 1) / 2) * height, vals, height, color=color, label=label)
    ax.set_yticks(y)
    ax.set_yticklabels(emotions)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Recall (% of clips of this emotion found)")
    ax.set_title("Recall of each emotion")
    ax.xaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def confusion_chart(res, color, title):
    cm = np.array(res["confusion_matrix"])
    names = res["emotions"]
    cmap = LinearSegmentedColormap.from_list("model", [CARD, color])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.tick_params(length=0)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            c = "#171719" if v > threshold else (TEXT if v > 0 else BAR_GRAY)
            ax.text(j, i, str(v), ha="center", va="center", color=c, fontsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("Real emotion")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def curves_chart(items):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for label, color, res in items:
        ax.plot(np.array(res["history"]["val_accuracy"]) * 100, color=color, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Validation accuracy during training")
    ax.yaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def show():
    items = []
    for tag, label, color in MODELS:
        res = load(tag)
        if res is not None:
            items.append((label, color, res))
    if not items:
        st.error("Emotion results not found in results/emotion. Train the emotion models first.")
        return

    section_title("Voice emotion analytics",
                  "4 emotions (angry, happy, neutral, sad) · tested on 400 clips of 2 speakers "
                  "that the models never saw in training")

    # Summary cards: best model first, chance level last
    ranked = sorted(items, key=lambda t: -t[2]["clip_accuracy"])
    cols = st.columns(len(items) + 1)
    for col, (label, color, res) in zip(cols, ranked):
        col.markdown(kpi_card(f"{label} · Accuracy", f"{res['clip_accuracy'] * 100:.1f}%",
                              f"Clip level · Macro F1 {res['macro_f1'] * 100:.1f}%", color),
                     unsafe_allow_html=True)
    cols[-1].markdown(kpi_card("Chance level", f"{CHANCE:.0f}%", "Random guessing, 4 emotions",
                               BAR_GRAY), unsafe_allow_html=True)

    st.info("Accuracy alone can hide weak emotions, so the charts also show F1 and the recall "
            "of every emotion. These scores belong to the emotion task only. "
            "They must not be compared with the genre scores.")

    section_title("Score comparison", "Overall scores and the recall of every emotion")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            show_fig(accuracy_chart(items))
    with c2:
        with st.container(border=True):
            show_fig(recall_chart(items))

    section_title("Confusion matrices",
                  "Rows are the real emotion, columns are the predicted emotion.")
    for start in range(0, len(items), 2):                 # two matrices per row
        row_items = items[start:start + 2]
        for col, (label, color, res) in zip(st.columns(2), row_items):
            with col:
                with st.container(border=True):
                    show_fig(confusion_chart(res, color, label))

        section_title("Robustness to background noise",
                  "Same unseen-speaker clips with hiss noise added (100 clips)")
    noise_path = EMO_DIR / "noise_table.json"
    if noise_path.exists():
        with open(noise_path) as f:
            noise = json.load(f)
        table = pd.DataFrame({"Condition": noise["conditions"]})
        for model_name, values in noise["models"].items():
            table[model_name] = [f"{v:.1f}%" for v in values]
        st.dataframe(table, hide_index=True)
        st.caption("Accuracy on 100 clips (25 per emotion) from the 2 speakers the models never saw. "
                   "'Noise training' means the model also learned from noisy copies of the training clips. "
                   "Noise training helped both models on noisy audio and cost a few points on clean audio. "
                   "With only 100 clips a score can move by about 9 points by chance, so small "
                   "differences are not real differences. The noise is artificial hiss, not real "
                   "WhatsApp noise.")
    else:
        st.info("Noise results not found. Run src/emotion/noise_table.py first.")

    with st.expander("See validation curves"):
        show_fig(curves_chart(items))

    st.warning("Limits: the models are trained on acted Urdu speech from about 10 speakers. "
               "They predict the emotion in the sound of a voice, not the real feeling of a person, "
               "and they are weaker on soft, calm voice notes and on other languages. "
               "Happy and neutral are confused most often.")