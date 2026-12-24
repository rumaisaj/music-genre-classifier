# app.py
# Genrefier: upload a song, play it on the vinyl, inspect the audio, get genre predictions.

import sys
from pathlib import Path

# Let Python find the files inside the "src" folder
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from predict import load_audio, predict_genre, AudioError
from performance_page import show as show_performance
from emotion_page import show as show_emotion
from styles import apply_theme, render_header, set_chart_style, LILAC, ROSE, BAR_GRAY
from extra_styles import apply_extra_theme, section_title
from player import show_html, vinyl_player_html, inspection_html, MAX_PLAYER_BYTES

st.set_page_config(page_title="Genrefier", page_icon="🎵", layout="wide")

apply_theme()
apply_extra_theme()
set_chart_style()

ICONS = {
    "blues": "🎺", "classical": "🎻", "country": "🤠", "disco": "🪩", "hiphop": "🎤",
    "jazz": "🎷", "metal": "🤘", "pop": "🎧", "reggae": "🌴", "rock": "🎸",
}


# ---------- Cached steps (nothing is repeated when you switch tabs) ----------
@st.cache_data(show_spinner=False, max_entries=5)
def get_audio(file_bytes, filename):
    return load_audio(file_bytes, filename)          # (audio, duration)


@st.cache_data(show_spinner=False, max_entries=5)
def get_prediction(file_bytes, filename):
    y, _ = get_audio(file_bytes, filename)
    return predict_genre(y)


@st.cache_data(show_spinner=False, max_entries=5)
def get_inspection(file_bytes, filename):
    y, duration = get_audio(file_bytes, filename)
    return inspection_html(y, duration)


# ---------- Result widgets ----------
def plot_probabilities(probs, color):
    order = np.argsort(probs)                        # smallest first
    names = [config.GENRES[i] for i in order]
    values = [probs[i] * 100 for i in order]

    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.barh(names, values, color=BAR_GRAY)
    bars[-1].set_color(color)                        # highest probability
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Probability (%)")
    fig.tight_layout()
    return fig


def result_hero(result):
    # show the model that is most confident about this song
    names = {"yamnet": "YAMNet", "cnn": "CNN", "mlp": "MLP"}
    best = max((n for n in names if f"{n}_probs" in result),
               key=lambda n: result[f"{n}_probs"].max())
    genre = result[f"{best}_genre"]
    confidence = float(result[f"{best}_probs"].max() * 100)
    source = f"{names[best]} model (most confident)"
    icon = ICONS.get(genre, "🎵")
    st.markdown(
        f'<div class="gf-result"><div class="gf-result-icon">{icon}</div>'
        f'<div class="gf-result-body">'
        f'<div class="gf-result-label">Predicted genre · {source}</div>'
        f'<div class="gf-result-genre">{genre.upper()}</div>'
        f'<div class="gf-result-conf">{confidence:.1f}% confidence</div>'
        f'<div class="gf-meter"><span style="width:{confidence:.1f}%"></span></div>'
        f'</div></div>',
        unsafe_allow_html=True)


def model_card(title, note, genre, probs, color):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(note)
        st.markdown(f'<div class="badge" style="color:{color}">{genre.upper()}</div>'
                    f'<div class="conf">{probs.max() * 100:.1f}% confidence</div>',
                    unsafe_allow_html=True)
        fig = plot_probabilities(probs, color)
        st.pyplot(fig)
        plt.close(fig)


# ---------- Tab 1: Predict Genre ----------
class _Clip:
    """A small holder, so a microphone recording works exactly like an uploaded file."""
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def prediction_tab():
    section_title("Upload or record your track",
                  "Supported formats: WAV and MP3 · at least 3 seconds long")
    source = st.radio("Audio source", ["Upload a file", "Record with microphone"],
                      horizontal=True, label_visibility="collapsed")

    if source == "Upload a file":
        uploaded = st.file_uploader("Upload an audio file", label_visibility="collapsed")
        if uploaded is None:
            st.info("Drop a WAV or MP3 file above to begin.")
            return
    else:
        recording = st.audio_input("Record audio", sample_rate=22050)
        if recording is None:
            st.info("Press the microphone button, play some music near your microphone "
                    "for at least 5 seconds, then press stop.")
            return
        uploaded = _Clip("microphone_recording.wav", recording.getvalue())

    file_bytes = uploaded.getvalue()

    # Check the file first (errors are shown nicely, the app never crashes)
    try:
        with st.spinner("Reading the audio..."):
            y, duration = get_audio(file_bytes, uploaded.name)
    except AudioError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Something went wrong while processing this file. Please try another one.")
        return

    # Vinyl player
    if len(file_bytes) <= MAX_PLAYER_BYTES:
        show_html(vinyl_player_html(file_bytes, uploaded.name, duration), height=370)
    else:
        st.audio(file_bytes)

    m1, m2, m3 = st.columns(3)
    m1.metric("File", uploaded.name)
    m2.metric("Duration", f"{duration:.1f} s")
    m3.metric("Format", uploaded.name.rsplit(".", 1)[-1].upper())

    # Analyze button
    file_key = f"{uploaded.name}:{len(file_bytes)}"
    if st.button("Analyze genre", type="primary"):
        st.session_state["analysed_key"] = file_key
    if st.session_state.get("analysed_key") != file_key:
        st.info("Press **Analyze genre** to inspect the audio and predict its genre.")
        return

    # Animated inspection (real waveform and spectrogram). It starts playing in the
    # browser right away, while the models run below.
    section_title("Audio inspection", "The real waveform and Mel Spectrogram of your track")
    show_html(get_inspection(file_bytes, uploaded.name), height=350)

    try:
        with st.spinner("Running the models..."):
            result = get_prediction(file_bytes, uploaded.name)
    except AudioError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Something went wrong while processing this file. Please try another one.")
        return

    # Prediction
    section_title("Genre prediction",
                  f"{result['num_segments']} segments analysed · probabilities averaged for each model")
    result_hero(result)

    names = [n for n in ("mlp", "cnn", "yamnet") if f"{n}_genre" in result]
    if len({result[f"{n}_genre"] for n in names}) == 1:
        st.success(f"All models agree: **{result['final_genre'].upper()}**.")
    else:
        st.warning("The models disagree, so treat this result with care.")

    columns = st.columns(3 if "yamnet_probs" in result else 2)
    col_mlp, col_cnn = columns[0], columns[1]
    with col_mlp:
        model_card("MLP model", "Learns from MFCC numbers",
                   result["mlp_genre"], result["mlp_probs"], ROSE)
    with col_cnn:
        model_card("CNN model", "Learns from the Mel Spectrogram image",
                   result["cnn_genre"], result["cnn_probs"], LILAC)
    if "yamnet_probs" in result:
        with columns[2]:
            model_card("YAMNet model", "Learns from sound features",
                       result["yamnet_genre"], result["yamnet_probs"], "#6FB3A8")

    table = pd.DataFrame({
        "Genre": config.GENRES,
        "MLP (%)": (result["mlp_probs"] * 100).round(1),
        "CNN (%)": (result["cnn_probs"] * 100).round(1),
    })
    if "yamnet_probs" in result:
        table["YAMNet (%)"] = (result["yamnet_probs"] * 100).round(1)
    with st.expander("See all probabilities in a table"):
        st.dataframe(table, hide_index=True)

    st.caption("Note: the models only know 10 genres, so they will always choose "
               "one of them, even for music from a different genre.")


# ---------- Header and navigation ----------
render_header()

tab_predict, tab_emotion, tab_performance = st.tabs(
    ["Predict Genre", "Voice Emotion", "Model Performance"])

with tab_predict:
    prediction_tab()

with tab_emotion:
    show_emotion()

with tab_performance:
    show_performance()