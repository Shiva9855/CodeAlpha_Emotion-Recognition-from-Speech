"""
feature_extraction.py
----------------------
Loads audio files and extracts MFCC-based acoustic features used for
Speech Emotion Recognition (SER).

  extract_features_flat()     -> 1D averaged feature vector
                                  (MFCC + chroma + mel + ZCR + RMSE)
  extract_features_sequence() -> 2D (time_steps, n_mfcc) MFCC sequence
                                  for CNN / LSTM / CNN-LSTM models
"""

import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 3.0
N_MFCC = 40
MAX_TIMESTEPS = 130


def load_audio(file_path, sr=SAMPLE_RATE, duration=DURATION):
    """Load audio and force a fixed duration (pad or truncate)."""
    y, sr = librosa.load(file_path, sr=sr)
    target_len = int(sr * duration)

    if len(y) > target_len:
        y = y[:target_len]
    else:
        y = np.pad(y, (0, max(0, target_len - len(y))), mode="constant")

    return y, sr


def add_noise(y, noise_factor=0.005):
    noise = np.random.randn(len(y))
    return y + noise_factor * noise


def pitch_shift(y, sr, n_steps=2):
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)


def time_stretch(y, rate=1.1):
    return librosa.effects.time_stretch(y=y, rate=rate)


def extract_features_flat(file_path, augment=None):
    """Returns a single 1D feature vector per file (MFCC/chroma/mel/ZCR/RMSE
    averaged over time). Use for classic ML models or simple Dense nets."""
    y, sr = load_audio(file_path)

    if augment == "noise":
        y = add_noise(y)
    elif augment == "pitch":
        y = pitch_shift(y, sr)
    elif augment == "stretch":
        y = time_stretch(y)

    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y).T, axis=0)
    rmse = np.mean(librosa.feature.rms(y=y).T, axis=0)

    return np.concatenate([mfcc, chroma, mel, zcr, rmse])


def extract_features_sequence(file_path, augment=None,
                               n_mfcc=N_MFCC, max_len=MAX_TIMESTEPS):
    """Returns a 2D (time_steps, n_mfcc) MFCC sequence, padded/truncated
    to a fixed length. Use for CNN / LSTM / CNN-LSTM models."""
    y, sr = load_audio(file_path)

    if augment == "noise":
        y = add_noise(y)
    elif augment == "pitch":
        y = pitch_shift(y, sr)
    elif augment == "stretch":
        y = time_stretch(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).T  # (time, n_mfcc)

    if mfcc.shape[0] > max_len:
        mfcc = mfcc[:max_len, :]
    else:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode="constant")

    return mfcc
