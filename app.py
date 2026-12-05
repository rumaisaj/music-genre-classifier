# app.py
# Streamlit app: upload a song, see visualizations, get genre predictions.

import sys
from pathlib import Path

# Let Python find the files inside the "src" folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from predict import predict_file, AudioError
from performance_page import show as show_performance

st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵", layout="wide")

PURPLE = "#6C5CE7"
GRAY = "#D5D8E0"

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

# ---------- Page style ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {
    background: linear-gradient(135deg, #6C5CE7 0%, #A29BFE 100%);
    padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;
}
.hero-title {font-size: 2.2rem; font-weight: 800; color: #FFFFFF;}
.hero-sub {font-size: 1.05rem; color: #F0EEFF; margin-top: 6px;}
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E6E8F0; border-radius: 14px;
    padding: 14px 18px; box-shadow: 0 1px 3px rgba(20, 20, 50, 0.06);
}
.badge {
    background: #EFEDFF; color: #4B3FD1; font-weight: 800; font-size: 1.8rem;
    padding: 10px 18px; border-radius: 12px; text-align: center; letter-spacing: 1px;
}
.conf {text-align: center; color: #6B7280; margin: 6px 0 10px;}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {font-size: 1.05rem; font-weight: 600; padding: 10px 18px;}
</style>
""", unsafe_allow_html=True)


# ---------- Cached prediction (does not repeat when you switch tabs) ----------
@st.cache_data(show_spinner=False, max_entries=5)
def analyse(file_bytes, filename):
    return predict_file(file_bytes, filename)


# ---------- Drawing helpers ----------
def plot_waveform(y):
    fig, ax = plt.subplots(figsize=(8, 3))
    librosa.display.waveshow(y, sr=config.SAMPLE_RATE, ax=ax, color=PURPLE)
    ax.set_title("Waveform")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    return fig


def plot_mel_spectrogram(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=config.SAMPLE_RATE, n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH, n_mels=config.N_MELS)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(8, 3))
    img = librosa.display.specshow(
        log_mel, sr=config.SAMPLE_RATE, hop_length=config.HOP_LENGTH,
        x_axis="time", y_axis="mel", ax=ax)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Mel Spectrogram")
    fig.tight_layout()
    return fig


def plot_probabilities(probs):
    order = np.argsort(probs)                      # smallest first
    names = [config.GENRES[i] for i in order]
    values = [probs[i] * 100 for i in order]

    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.barh(names, values, color=GRAY)
    bars[-1].set_color(PURPLE)                     # highest probability
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Probability (%)")
    fig.tight_layout()
    return fig


def show_model_result(title, note, genre, probs):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(note)
        st.markdown(f'<div class="badge">{genre.upper()}</div>'
                    f'<div class="conf">{probs.max() * 100:.1f}% confidence</div>',
                    unsafe_allow_html=True)
        fig = plot_probabilities(probs)
        st.pyplot(fig)
        plt.close(fig)


# ---------- Tab 1: Predict Genre ----------
def prediction_tab():
    uploaded = st.file_uploader("Upload an audio file (WAV or MP3)")
    if uploaded is None:
        st.info("Please upload an audio file to begin.")
        return

    file_bytes = uploaded.getvalue()

    try:
        with st.spinner("Analyzing the audio... (the first time can take about 30 seconds)"):
            result, y, duration = analyse(file_bytes, uploaded.name)
    except AudioError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Something went wrong while processing this file. Please try another one.")
        return

    # Audio player and file info
    audio_format = "audio/mp3" if uploaded.name.lower().endswith(".mp3") else "audio/wav"
    st.audio(file_bytes, format=audio_format)

    m1, m2, m3 = st.columns(3)
    m1.metric("File", uploaded.name)
    m2.metric("Duration", f"{duration:.1f} s")
    m3.metric("Segments analysed", result["num_segments"])

    # Visualizations
    st.subheader("Audio Visualization")
    col1, col2 = st.columns(2)
    with col1:
        fig = plot_waveform(y)
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig = plot_mel_spectrogram(y)
        st.pyplot(fig)
        plt.close(fig)

    # Predictions
    st.subheader("Genre Prediction")
    col_mlp, col_cnn = st.columns(2)
    with col_mlp:
        show_model_result("MLP model", "Learns from MFCC numbers",
                          result["mlp_genre"], result["mlp_probs"])
    with col_cnn:
        show_model_result("CNN model", "Learns from the Mel Spectrogram image",
                          result["cnn_genre"], result["cnn_probs"])

    if result["mlp_genre"] == result["cnn_genre"]:
        st.success(f"Both models agree: **{result['cnn_genre'].upper()}**.")
    else:
        st.warning("The two models disagree. The CNN is usually more accurate.")

    # Probability table
    table = pd.DataFrame({
        "Genre": config.GENRES,
        "MLP (%)": (result["mlp_probs"] * 100).round(1),
        "CNN (%)": (result["cnn_probs"] * 100).round(1),
    })
    with st.expander("See all probabilities in a table"):
        st.dataframe(table, hide_index=True)

    st.caption("Note: the models only know 10 genres, so they will always choose "
               "one of them, even for music from a different genre.")


# ---------- Header ----------
st.markdown("""
<div class="hero">
    <div class="hero-title">🎵 Music Genre Classifier</div>
    <div class="hero-sub">Upload a song and let two AI models (MLP and CNN) guess its genre.</div>
</div>
""", unsafe_allow_html=True)

# ---------- Tabs (switching tabs keeps your result) ----------
tab_predict, tab_performance = st.tabs(["🎵 Predict Genre", "📊 Model Performance"])

with tab_predict:
    prediction_tab()

with tab_performance:
    show_performance()