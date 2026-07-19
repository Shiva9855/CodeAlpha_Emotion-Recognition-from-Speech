"""
dataset_loader.py
------------------
Parses file names from RAVDESS, TESS, EMO-DB (Berlin), and your OWN
recordings, mapping them to a UNIFIED emotion label set:

    ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise']

Expected folder layout:

    data/
      RAVDESS/Actor_01/03-01-05-01-01-01-01.wav
      TESS/OAF_angry/OAF_back_angry.wav
      EMODB/03a01Fa.wav
      OWN/<emotion>/sample_01.wav          (folder name = emotion label)
"""

import os
import glob
import pandas as pd

UNIFIED_EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]


# ----------------------------------------------------------------------
# RAVDESS: modality-vc-emotion-intensity-stmt-rep-actor.wav
# ----------------------------------------------------------------------
RAVDESS_MAP = {
    "01": "neutral", "02": "neutral", "03": "happy", "04": "sad",
    "05": "angry", "06": "fear", "07": "disgust", "08": "surprise",
}


def load_ravdess(root_dir):
    rows = []
    files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    for f in files:
        parts = os.path.basename(f).split("-")
        if len(parts) < 3:
            continue
        emotion = RAVDESS_MAP.get(parts[2])
        if emotion:
            rows.append({"path": f, "emotion": emotion})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# TESS: emotion word appears directly in the filename
# ----------------------------------------------------------------------
TESS_MAP = {
    "angry": "angry", "disgust": "disgust", "fear": "fear", "happy": "happy",
    "neutral": "neutral", "sad": "sad", "ps": "surprise", "pleasant_surprise": "surprise",
}


def load_tess(root_dir):
    rows = []
    files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    for f in files:
        name = os.path.basename(f).lower()
        emotion = None
        for key, val in TESS_MAP.items():
            if key in name:
                emotion = val
                break
        if emotion:
            rows.append({"path": f, "emotion": emotion})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# EMO-DB (Berlin): 6th character of the filename holds the emotion code
# ----------------------------------------------------------------------
EMODB_MAP = {
    "W": "angry", "L": "neutral", "E": "disgust", "A": "fear",
    "F": "happy", "T": "sad", "N": "neutral",
}


def load_emodb(root_dir):
    rows = []
    files = glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True)
    for f in files:
        name = os.path.basename(f)
        if len(name) < 6:
            continue
        emotion = EMODB_MAP.get(name[5].upper())
        if emotion:
            rows.append({"path": f, "emotion": emotion})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Combine everything found on disk
# ----------------------------------------------------------------------
def load_all_datasets(ravdess_dir=None, tess_dir=None, emodb_dir=None):
    dfs = []

    if ravdess_dir and os.path.isdir(ravdess_dir):
        df = load_ravdess(ravdess_dir)
        df["dataset"] = "RAVDESS"
        dfs.append(df)
        print(f"RAVDESS: {len(df)} files loaded")

    if tess_dir and os.path.isdir(tess_dir):
        df = load_tess(tess_dir)
        df["dataset"] = "TESS"
        dfs.append(df)
        print(f"TESS: {len(df)} files loaded")

    if emodb_dir and os.path.isdir(emodb_dir):
        df = load_emodb(emodb_dir)
        df["dataset"] = "EMODB"
        dfs.append(df)
        print(f"EMO-DB: {len(df)} files loaded")

    if not dfs:
        raise ValueError(
            "No dataset directories found. Please check your paths in config.py"
        )

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df[full_df["emotion"].isin(UNIFIED_EMOTIONS)].reset_index(drop=True)
    return full_df
