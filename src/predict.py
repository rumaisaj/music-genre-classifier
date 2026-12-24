# src/predict.py
# Backend: validates an audio file, cuts it into segments, predicts the genre
# with both models, and averages the probabilities of all segments.

import os
import tempfile
from pathlib import Path

import numpy as np
import librosa
import joblib
from tensorflow import keras

import config
from feature_extraction import segment_audio, extract_features
from yamnet_model import YAMNET_PATH, yamnet_features

ALLOWED_EXTENSIONS = (".wav", ".mp3")
MAX_DURATION = 600          # reject audio longer than 10 minutes (seconds)


class AudioError(Exception):
    """Raised when the audio file is invalid. The message is safe to show to the user."""
    pass


# ---------- Load the saved models only once ----------
_cache = {}


def load_models():
    if "models" not in _cache:
        mlp = keras.models.load_model(config.MODELS_DIR / "mlp_model.keras")
        cnn = keras.models.load_model(config.MODELS_DIR / "cnn_model.keras")
        scaler = joblib.load(config.MODELS_DIR / "mlp_scaler.joblib")
        _cache["models"] = (mlp, cnn, scaler)
    return _cache["models"]


# ---------- Step 1: check and load the audio ----------
def load_audio(file_bytes, filename):
    """Validate the uploaded file and return (audio_array, duration_in_seconds)."""
    if not file_bytes:
        raise AudioError("The uploaded file is empty.")

    extension = os.path.splitext(filename)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise AudioError("Unsupported file format. Please upload a WAV or MP3 file.")

    # Save to a temporary file so librosa can read it
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name
        y, _ = librosa.load(temp_path, sr=config.SAMPLE_RATE, mono=True)
    except Exception:
        raise AudioError("The audio file is corrupted or cannot be read.")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if len(y) == 0:
        raise AudioError("The audio file contains no sound data.")

    duration = len(y) / config.SAMPLE_RATE
    if duration < config.MIN_DURATION:
        raise AudioError(
            f"The audio is too short ({duration:.1f}s). "
            f"Please upload at least {config.MIN_DURATION:.0f} seconds.")
    if duration > MAX_DURATION:
        raise AudioError("The audio is too long. Please upload a file under 10 minutes.")
    if np.max(np.abs(y)) < 1e-4:
        raise AudioError("The audio is silent. Please upload a file with sound.")

    return y, duration


# ---------- Step 2: predict the genre ----------
def predict_genre(y):
    """Predict the genre with both models. Returns a dictionary of results."""
    try:
        mlp, cnn, scaler = load_models()

        segments = segment_audio(y)
        mfcc_list, mel_list = [], []
        for segment in segments:
            mfcc_vec, mel_img = extract_features(segment)
            mfcc_list.append(mfcc_vec)
            mel_list.append(mel_img)

        mfccs = np.array(mfcc_list)
        mels = np.array(mel_list).astype(np.float32)[..., np.newaxis]

        # Predict every segment, then average the probabilities
        mlp_probs = mlp.predict(scaler.transform(mfccs), verbose=0).mean(axis=0)
        cnn_probs = cnn.predict(mels, batch_size=64, verbose=0).mean(axis=0)

        # Third model (only if it has been trained)
        extra = {}
        final_probs = cnn_probs
        if YAMNET_PATH.exists():
            if "yamnet" not in _cache:
                _cache["yamnet"] = joblib.load(YAMNET_PATH)
            saved = _cache["yamnet"]
            yamnet_probs = saved["model"].predict_proba(yamnet_features(y)).mean(axis=0)
            w = saved["weight"]
            final_probs = w * yamnet_probs + (1 - w) * (cnn_probs + mlp_probs) / 2
            extra = {"yamnet_probs": yamnet_probs,
                     "yamnet_genre": config.GENRES[int(np.argmax(yamnet_probs))]}
    except Exception:
        raise AudioError("The audio could not be processed. Please try another file.")

    return {
        "num_segments": len(segments),
        **extra,
        "final_probs": final_probs,
        "final_genre": config.GENRES[int(np.argmax(final_probs))],
        "mlp_probs": mlp_probs,
        "cnn_probs": cnn_probs,
        "mlp_genre": config.GENRES[int(np.argmax(mlp_probs))],
        "cnn_genre": config.GENRES[int(np.argmax(cnn_probs))],
    }


def predict_file(file_bytes, filename):
    """Full pipeline: validate -> predict. Returns (result, audio, duration)."""
    y, duration = load_audio(file_bytes, filename)
    result = predict_genre(y)
    return result, y, duration


# ---------- Quick test when you run this file directly ----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        test_path = Path(sys.argv[1])
    else:
        test_path = config.DATASET_DIR / "rock" / "rock.00000.wav"

    print("Test file:", test_path.name)
    with open(test_path, "rb") as f:
        data = f.read()

    result, y, duration = predict_file(data, test_path.name)
    print(f"Duration: {duration:.1f}s | Segments: {result['num_segments']}")

    for name in ("mlp", "cnn"):
        print(f"\n{name.upper()} prediction: {result[name + '_genre']}")
        order = np.argsort(result[name + "_probs"])[::-1]
        for i in order[:3]:
            print(f"  {config.GENRES[i]:<10} {result[name + '_probs'][i] * 100:5.1f}%")

    # ---------- Error handling tests ----------
    print("\n===== ERROR HANDLING TESTS =====")
    bad_inputs = [
        ("empty.wav", b""),
        ("notes.txt", b"hello"),
        ("fake.wav", b"this is not real audio data"),
    ]
    for name, content in bad_inputs:
        try:
            load_audio(content, name)
            print(f"PROBLEM: {name} was accepted but should fail")
        except AudioError as error:
            print(f"OK  {name:<10} -> {error}")