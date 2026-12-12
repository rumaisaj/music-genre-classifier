# src/emotion/emotion_features.py
# Shared tools of the emotion feature: settings and the functions that turn a voice
# recording into features. The same functions are used for training and for prediction.

import numpy as np
import librosa

SAMPLE_RATE = 16000        # speech is converted to 16 kHz
WINDOW_SECONDS = 3.0       # every piece is 3 seconds long
HOP_SECONDS = 1.5          # 50% overlap between pieces
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64
N_MFCC = 40
TRIM_DB = 30               # silence quieter than this (below the loudest part) is cut away
MEL_FRAMES = int(WINDOW_SECONDS * SAMPLE_RATE) // HOP_LENGTH + 1      # 188
VECTOR_SIZE = N_MFCC * 2 + 6                                          # 86

# The 7 emotions of UrduSER (alphabetical). A label number is the position in this list.
ALL_EMOTIONS = ["angry", "boredom", "disgust", "fear", "happy", "neutral", "sad"]


def prepare_audio(y):
    """Cuts the silence at the start and end, and makes the loudness similar."""
    trimmed, _ = librosa.effects.trim(y, top_db=TRIM_DB)
    if len(trimmed) >= int(0.3 * SAMPLE_RATE):      # keep the original if almost nothing is left
        y = trimmed
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


def split_windows(y):
    """Cuts the audio into 3-second pieces (short audio is padded with silence)."""
    size = int(WINDOW_SECONDS * SAMPLE_RATE)
    hop = int(HOP_SECONDS * SAMPLE_RATE)
    if len(y) <= size:
        return [np.pad(y, (0, size - len(y)))]

    windows, start = [], 0
    while start + size <= len(y):
        windows.append(y[start:start + size])
        start += hop
    if start - hop + size < len(y):                  # the end of the audio is not covered yet
        windows.append(y[-size:])
    return windows


def window_features(window):
    """One 3-second piece -> (86 numbers for the MLP, Mel Spectrogram for the CNN)."""
    mel = librosa.feature.melspectrogram(
        y=window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmax=SAMPLE_RATE // 2)
    log_mel = librosa.power_to_db(mel, ref=np.max)               # values from -80 to 0

    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=N_MFCC)
    rms = librosa.feature.rms(y=window, frame_length=N_FFT, hop_length=HOP_LENGTH)
    zcr = librosa.feature.zero_crossing_rate(window, frame_length=N_FFT, hop_length=HOP_LENGTH)
    centroid = librosa.feature.spectral_centroid(
        y=window, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH)

    extra = [rms.mean(), rms.std(), zcr.mean(), zcr.std(), centroid.mean(), centroid.std()]
    vector = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), extra]).astype(np.float32)
    mel_image = ((log_mel + 80.0) / 80.0).astype(np.float16)     # values from 0 to 1
    return vector, mel_image