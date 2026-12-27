# src/emotion_page.py
# The "Voice Emotion" tab of Genrefier: upload or record a voice note, get the emotion.

import sys
from pathlib import Path

# Let Python find predict_emotion.py (it lives in src/emotion)
sys.path.insert(0, str(Path(__file__).resolve().parent / "emotion"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import predict_emotion as pe
from styles import LILAC, ROSE, BAR_GRAY
from extra_styles import section_title
from player import show_html, inspection_html

ICONS = {"angry": "😠", "happy": "😊", "neutral": "😐", "sad": "😢"}


# ---------- Cached steps ----------
@st.cache_data(show_spinner=False, max_entries=5)
def get_voice(file_bytes):
    return pe.load_voice(file_bytes)              # (audio, duration)


@st.cache_data(show_spinner=False, max_entries=5)
def get_emotion(file_bytes):
    y, _ = get_voice(file_bytes)
    return pe.predict_emotion(y)


@st.cache_data(show_spinner=False, max_entries=5)
def get_inspection(file_bytes):
    y, duration = get_voice(file_bytes)
    return inspection_html(y, duration, sr=pe.SAMPLE_RATE, voice=True)


# ---------- Widgets ----------
def plot_probabilities(probs, color):
    order = np.argsort(probs)                     # smallest first
    names = [pe.EMOTIONS[i] for i in order]
    values = [probs[i] * 100 for i in order]
    fig, ax = plt.subplots(figsize=(5, 2.6))
    bars = ax.barh(names, values, color=BAR_GRAY)
    bars[-1].set_color(color)                     # highest probability
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Probability (%)")
    fig.tight_layout()
    return fig


def best_model(result):
    mlp_conf = float(result["mlp_probs"].max() * 100)
    cnn_conf = float(result["cnn_probs"].max() * 100)
    if mlp_conf > cnn_conf:
        return "MLP", result["mlp_emotion"], mlp_conf
    return "CNN", result["cnn_emotion"], cnn_conf


def result_hero(result):
    model, emotion, confidence = best_model(result)
    st.markdown(
        f'<div class="gf-result"><div class="gf-result-icon">{ICONS.get(emotion, "🎙️")}</div>'
        f'<div class="gf-result-body">'
        f'<div class="gf-result-label">Emotion in the voice · {model} model (higher confidence)</div>'
        f'<div class="gf-result-genre">{emotion.upper()}</div>'
        f'<div class="gf-result-conf">{confidence:.1f}% confidence</div>'
        f'<div class="gf-meter"><span style="width:{confidence:.1f}%"></span></div>'
        f'</div></div>',
        unsafe_allow_html=True)


def model_card(title, note, emotion, probs, color):
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.caption(note)
        st.markdown(f'<div class="badge" style="color:{color}">{emotion.upper()}</div>'
                    f'<div class="conf">{probs.max() * 100:.1f}% confidence</div>',
                    unsafe_allow_html=True)
        fig = plot_probabilities(probs, color)
        st.pyplot(fig)
        plt.close(fig)


# ---------- The page ----------
def show():
    section_title("Upload or record a voice note",
                  "Supported formats: WAV and MP3 · at least 1 second of speech")
    source = st.radio("Voice source", ["Upload a file", "Record with microphone"],
                      horizontal=True, label_visibility="collapsed", key="emo_source")

    if source == "Upload a file":
        uploaded = st.file_uploader("Upload a voice note", type=["wav", "mp3"],
                                    label_visibility="collapsed", key="emo_upload")
        if uploaded is None:
            st.info("Drop a WAV or MP3 voice note above to begin.")
            return
        file_bytes, name = uploaded.getvalue(), uploaded.name
    else:
        recording = st.audio_input("Record your voice", sample_rate=16000, key="emo_record")
        if recording is None:
            st.info("Press the microphone button, speak for a few seconds, then press stop.")
            return
        file_bytes, name = recording.getvalue(), "microphone_recording.wav"

    # Check the file first (errors are shown nicely, the app never crashes)
    try:
        with st.spinner("Reading the audio..."):
            y, duration = get_voice(file_bytes)
    except pe.EmotionAudioError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Something went wrong while processing this file. Please try another one.")
        return

    st.audio(file_bytes)
    m1, m2 = st.columns(2)
    m1.metric("File", name)
    m2.metric("Duration", f"{duration:.1f} s")

    # Analyze button
    file_key = f"{name}:{len(file_bytes)}"
    if st.button("Analyze emotion", type="primary", key="emo_button"):
        st.session_state["emo_analysed_key"] = file_key
    if st.session_state.get("emo_analysed_key") != file_key:
        st.info("Press **Analyze emotion** to inspect the voice and predict its emotion.")
        return

    # Animated inspection (real waveform and spectrogram), same as the genre tab.
    section_title("Audio inspection", "The real waveform and Mel Spectrogram of your voice note")
    show_html(get_inspection(file_bytes), height=350)

    try:
        with st.spinner("Running the MLP and CNN models..."):
            result = get_emotion(file_bytes)
    except Exception:
        st.error("Something went wrong while analysing this file. Please try another one.")
        return

    section_title("Emotion prediction",
                  f"{result['num_windows']} piece(s) of 3 seconds analysed · probabilities averaged")
    result_hero(result)

    if result["mlp_emotion"] == result["cnn_emotion"]:
        st.success(f"Both models agree: **{result['cnn_emotion'].upper()}**.")
    else:
        model, _, _ = best_model(result)
        st.warning(f"The two models disagree. Showing the {model} result "
                   "because its confidence is higher.")

    col_mlp, col_cnn = st.columns(2)
    with col_mlp:
        model_card("MLP model", "Learns from 86 voice numbers",
                   result["mlp_emotion"], result["mlp_probs"], ROSE)
    with col_cnn:
        model_card("CNN model", "Learns from the Mel Spectrogram image",
                   result["cnn_emotion"], result["cnn_probs"], LILAC)

    table = pd.DataFrame({
        "Emotion": pe.EMOTIONS,
        "MLP (%)": (result["mlp_probs"] * 100).round(1),
        "CNN (%)": (result["cnn_probs"] * 100).round(1),
    })
    with st.expander("See all probabilities in a table"):
        st.dataframe(table, hide_index=True)

    st.caption("Note: this predicts the emotion in the sound of the voice (4 emotions: "
               "angry, happy, neutral, sad). It does not know how the person really feels. "
               "The models were trained on Urdu acted speech and are about 60% accurate "
               "on new speakers.")