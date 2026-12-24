# src/performance_page.py
# The "Model Performance" dashboard. It only reads results saved during training.

import json
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import config
from styles import LILAC, ROSE, CARD, TEXT, BAR_GRAY
from extra_styles import section_title, kpi_card
from emotion_performance import show as show_emotion_performance

COLORS = {"CNN": LILAC, "MLP": ROSE, "YAMNet": "#6FB3A8"}


def load_results(name):
    path = config.RESULTS_DIR / f"{name}_results.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def comparison_chart(results):
    labels = ["Segment level", "Track level"]
    x = np.arange(len(labels))
    width = 0.8 / len(results)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, r in enumerate(results):
        values = [r["segment_accuracy"] * 100, r["track_accuracy"] * 100]
        position = x - 0.4 + width / 2 + i * width
        bars = ax.bar(position, values, width, color=COLORS[r["model"]], label=r["model"])
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Test accuracy of all models")
    ax.yaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    return fig


def genre_chart(results):
    """Accuracy of every genre, worked out from the saved confusion matrices."""
    genres = results[0]["genres"]
    y = np.arange(len(genres))
    height = 0.8 / len(results)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for i, r in enumerate(results):
        cm = np.array(r["confusion_matrix"])
        values = np.diag(cm) / np.maximum(cm.sum(axis=1), 1) * 100
        position = y - 0.4 + height / 2 + i * height
        ax.barh(position, values, height, color=COLORS[r["model"]], label=r["model"])
    ax.set_yticks(y)
    ax.set_yticklabels(genres)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Track-level accuracy (%)")
    ax.set_title("Accuracy for each genre")
    ax.xaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    return fig


def confusion_chart(result):
    name = result["model"]
    cm = np.array(result["confusion_matrix"])
    genres = result["genres"]
    cmap = LinearSegmentedColormap.from_list("model", [CARD, COLORS[name]])

    fig, ax = plt.subplots(figsize=(6, 5.6))
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(len(genres)))
    ax.set_xticklabels(genres, rotation=45, ha="right")
    ax.set_yticks(range(len(genres)))
    ax.set_yticklabels(genres)
    ax.tick_params(length=0)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            if value > threshold:
                text_color = "#171719"
            elif value > 0:
                text_color = TEXT
            else:
                text_color = BAR_GRAY
            ax.text(j, i, str(value), ha="center", va="center", color=text_color, fontsize=9)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("Real genre")
    ax.set_title(f"{name} confusion matrix")
    fig.tight_layout()
    return fig


def show_genre():
    mlp = load_results("mlp")
    cnn = load_results("cnn")
    if mlp is None or cnn is None:
        st.error("Results not found. Please train both models first "
                 "(train_mlp.py and train_cnn.py).")
        return

    yamnet = load_results("yamnet")
    results = [r for r in (cnn, mlp, yamnet) if r is not None]

    n_tracks = int(np.array(cnn["confusion_matrix"]).sum())
    section_title("Model analytics",
                  f"All models tested on {n_tracks} unseen tracks that they never saw in training")

    # Row 1: track accuracy
    for col, r in zip(st.columns(len(results)), results):
        col.markdown(kpi_card(f"{r['model']} · Track accuracy",
                              f"{r['track_accuracy'] * 100:.2f}%",
                              "Final score per song", COLORS[r["model"]]),
                     unsafe_allow_html=True)

    # Row 2: segment accuracy
    for col, r in zip(st.columns(len(results)), results):
        piece = "10-second" if r["model"] == "YAMNet" else "3-second"
        col.markdown(kpi_card(f"{r['model']} · Segment accuracy",
                              f"{r['segment_accuracy'] * 100:.2f}%",
                              f"Per {piece} piece", COLORS[r["model"]]),
                     unsafe_allow_html=True)

    ranked = sorted(results, key=lambda r: r["track_accuracy"], reverse=True)
    difference = (ranked[0]["track_accuracy"] - ranked[1]["track_accuracy"]) * 100
    st.success(f"The {ranked[0]['model']} performs best, by {difference:.1f} "
               "percentage points over the next model at track level.")

    section_title("Accuracy comparison", "Overall scores and the score for every genre")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            show_fig(comparison_chart(results))
    with col2:
        with st.container(border=True):
            show_fig(genre_chart(results))

    section_title("Confusion matrices",
                  "Rows are the real genre, columns are the predicted genre. "
                  "Numbers on the diagonal are correct predictions.")
    for col, r in zip(st.columns(len(results)), results):
        with col:
            with st.container(border=True):
                show_fig(confusion_chart(r))

    with st.expander("See training curves"):
        col5, col6 = st.columns(2)
        for col, name in ((col5, "mlp"), (col6, "cnn")):
            path = config.RESULTS_DIR / f"{name}_training_curves.png"
            if path.exists():
                col.image(str(path), caption=f"{name.upper()} training")


def show():
    view = st.radio("Task", ["Music Genre", "Voice Emotion"], horizontal=True,
                    label_visibility="collapsed", key="perf_view")
    if view == "Music Genre":
        show_genre()
    else:
        show_emotion_performance()