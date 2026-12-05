# src/config.py
# All project settings live here, so every other file uses the same values.

from pathlib import Path

# ---------- Folders ----------
BASE_DIR = Path(__file__).resolve().parent.parent          # project root
DATASET_DIR = BASE_DIR / "dataset" / "archive" / "Data" / "genres_original"
FEATURES_DIR = BASE_DIR / "features"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# ---------- Files ----------
TRACKS_CSV = FEATURES_DIR / "tracks.csv"                   # list of all tracks

# ---------- Genres (alphabetical order) ----------
GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]

# ---------- Audio settings ----------
SAMPLE_RATE = 22050        # audio is converted to this sample rate
SEGMENT_SECONDS = 3        # length of each small piece
SEGMENT_OVERLAP = 0.5      # 50% overlap between pieces
MIN_DURATION = 3.0         # minimum audio length in seconds

# ---------- Feature settings ----------
N_MFCC = 20                # number of MFCC values (for MLP)
N_MELS = 128               # height of Mel Spectrogram (for CNN)
N_FFT = 2048
HOP_LENGTH = 512

# ---------- Data split (by original track) ----------
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15
RANDOM_SEED = 42           # keeps the split the same every time