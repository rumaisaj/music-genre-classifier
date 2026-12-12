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

MLP_COLOR = ROSE        # MLP is always rose
CNN_COLOR = LILAC       # CNN is always gold


def load_results(name):
    path = config.RESULTS_DIR / f"{name}_results.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def comparison_chart(mlp, cnn):
    labels = ["Segment level", "Track level"]
    mlp_vals = [mlp["segment_accuracy"] * 100, mlp["track_accuracy"] * 100]
    cnn_vals = [cnn["segment_accuracy"] * 100, cnn["track_accuracy"] * 100]
    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7, 4.6))
    bars1 = ax.bar(x - width / 2, mlp_vals, width, color=MLP_COLOR, label="MLP")
    bars2 = ax.bar(x + width / 2, cnn_vals, width, color=CNN_COLOR, label="CNN")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{bar.get_height():.1f}%", ha="center", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MLP vs CNN: test accuracy")
    ax.yaxis.grid(True, color=BAR_GRAY, alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    return fig


def genre_chart(mlp, cnn):
    """Accuracy of every genre, worked out from the saved confusion matrices."""
    genres = mlp["genres"]

    def per_genre(result):
        cm = np.array(result["confusion_matrix"])
        return np.diag(cm) / np.maximum(cm.sum(axis=1), 1) * 100

    m_vals, c_vals = per_genre(mlp), per_genre(cnn)
    y = np.arange(len(genres))
    height = 0.38

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(y - height / 2, m_vals, height, color=MLP_COLOR, label="MLP")
    ax.barh(y + height / 2, c_vals, height, color=CNN_COLOR, label="CNN")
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


def confusion_chart(result, color, title):
    cm = np.array(result["confusion_matrix"])
    genres = result["genres"]
    cmap = LinearSegmentedColormap.from_list("model", [CARD, color])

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
    ax.set_title(title)
    fig.tight_layout()
    return fig


def show_genre():
    mlp = load_results("mlp")
    cnn = load_results("cnn")
    if mlp is None or cnn is None:
        st.error("Results not found. Please train both models first "
                 "(train_mlp.py and train_cnn.py).")
        return

    n_tracks = int(np.array(cnn["confusion_matrix"]).sum())
    section_title("Model analytics",
                  f"MLP vs CNN, tested on {n_tracks} unseen tracks that the models never saw in training")

    cards = [
        ("CNN · Track accuracy", cnn["track_accuracy"], "Final score per song", CNN_COLOR),
        ("MLP · Track accuracy", mlp["track_accuracy"], "Final score per song", MLP_COLOR),
        ("CNN · Segment accuracy", cnn["segment_accuracy"], "Per 3-second piece", CNN_COLOR),
        ("MLP · Segment accuracy", mlp["segment_accuracy"], "Per 3-second piece", MLP_COLOR),
    ]
    for col, (label, value, sub, color) in zip(st.columns(4), cards):
        col.markdown(kpi_card(label, f"{value * 100:.2f}%", sub, color), unsafe_allow_html=True)

    better = "CNN" if cnn["track_accuracy"] > mlp["track_accuracy"] else "MLP"
    difference = abs(cnn["track_accuracy"] - mlp["track_accuracy"]) * 100
    st.success(f"The {better} performs better, by {difference:.1f} percentage points at track level.")

    section_title("Accuracy comparison", "Overall scores and the score for every genre")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            show_fig(comparison_chart(mlp, cnn))
    with col2:
        with st.container(border=True):
            show_fig(genre_chart(mlp, cnn))

    section_title("Confusion matrices",
                  "Rows are the real genre, columns are the predicted genre. "
                  "Numbers on the diagonal are correct predictions.")
    col3, col4 = st.columns(2)
    with col3:
        with st.container(border=True):
            show_fig(confusion_chart(mlp, MLP_COLOR, "MLP confusion matrix"))
    with col4:
        with st.container(border=True):
            show_fig(confusion_chart(cnn, CNN_COLOR, "CNN confusion matrix"))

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