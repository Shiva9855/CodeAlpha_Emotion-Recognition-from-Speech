"""
config.py
----------
Central place to set dataset paths and hyperparameters.
Edit the *_DIR paths below to match where you put each dataset.
"""

import os

# ----------------------------------------------------------------------
# Dataset paths (folders that don't exist are simply skipped)
# ----------------------------------------------------------------------
RAVDESS_DIR = "data/RAVDESS"
TESS_DIR = "data/TESS"
EMODB_DIR = "data/EMODB"

# ----------------------------------------------------------------------
# Feature extraction settings
# ----------------------------------------------------------------------
N_MFCC = 40
MAX_TIMESTEPS = 130            # fixed sequence length fed into CNN/LSTM
SAMPLE_RATE = 22050
DURATION = 3.0                 # seconds, every clip is padded/truncated to this

# ----------------------------------------------------------------------
# Training settings
# ----------------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 60
LEARNING_RATE = 1e-3

# ----------------------------------------------------------------------
# Output paths
# ----------------------------------------------------------------------
OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "ser_model.pt")
ENCODER_PATH = os.path.join(OUTPUT_DIR, "label_encoder.pkl")
SCALER_PATH = os.path.join(OUTPUT_DIR, "scaler.pkl")
FEATURES_CACHE = os.path.join(OUTPUT_DIR, "features_cache.npz")
MODEL_META_PATH = os.path.join(OUTPUT_DIR, "model_meta.pkl")
