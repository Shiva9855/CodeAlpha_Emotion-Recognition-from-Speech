"""
app.py
-------
Streamlit web app for Speech Emotion Recognition.

Usage:
    streamlit run app.py

Lets you either upload a .wav file or record live from your browser
microphone, then shows the predicted emotion with a probability chart.
"""

import os
import pickle
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import torch
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from utils.feature_extraction import extract_features_sequence
from models.architectures import get_model


st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered",
)

EMOTION_EMOJI = {
    "neutral": "😐", "happy": "😄", "sad": "😢", "angry": "😠",
    "fear": "😨", "disgust": "🤢", "surprise": "😲",
}

EMOTION_COLOR = {
    "neutral": "#9aa0a6", "happy": "#f4c542", "sad": "#4a7fd6", "angry": "#e2504a",
    "fear": "#7c53c2", "disgust": "#5aa06b", "surprise": "#e08fc0",
}


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the trained model + label encoder + scaler once, cache across reruns."""
    if not os.path.exists(config.MODEL_META_PATH):
        return None

    with open(config.MODEL_META_PATH, "rb") as f:
        meta = pickle.load(f)

    model = get_model(meta["model_name"], meta["n_mfcc"], meta["num_classes"])
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location="cpu"))
    model.eval()

    with open(config.ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    with open(config.SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, le, scaler


def predict_emotion(file_path, model, le, scaler):
    feat = extract_features_sequence(file_path)
    t_steps, n_mfcc = feat.shape
    feat_scaled = scaler.transform(feat.reshape(-1, n_mfcc)).reshape(1, t_steps, n_mfcc)
    X = torch.tensor(feat_scaled, dtype=torch.float32)

    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).numpy()[0]

    pred_idx = int(np.argmax(probs))
    return {
        "predicted_emotion": le.inverse_transform([pred_idx])[0],
        "confidence": float(probs[pred_idx]),
        "all_probabilities": {cls: float(p) for cls, p in zip(le.classes_, probs)},
    }


def plot_waveform(file_path):
    y, sr = librosa.load(file_path, sr=None)
    fig, ax = plt.subplots(figsize=(8, 2))
    librosa.display.waveshow(y, sr=sr, ax=ax, color="#6c5ce7")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")
    fig.tight_layout()
    return fig


def render_result(result):
    emotion = result["predicted_emotion"]
    confidence = result["confidence"]
    emoji = EMOTION_EMOJI.get(emotion, "🎧")

    st.markdown(
        f"""
        <div style="text-align:center; padding: 1.5rem 0;">
            <div style="font-size: 4rem;">{emoji}</div>
            <div style="font-size: 1.8rem; font-weight: 700; text-transform: capitalize;">
                {emotion}
            </div>
            <div style="font-size: 1rem; color: #888;">
                {confidence*100:.1f}% confidence
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    probs_df = pd.DataFrame(
        sorted(result["all_probabilities"].items(), key=lambda x: x[1], reverse=True),
        columns=["Emotion", "Probability"],
    )
    probs_df["Probability (%)"] = probs_df["Probability"] * 100

    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors = [EMOTION_COLOR.get(e, "#888") for e in probs_df["Emotion"]]
    ax.barh(probs_df["Emotion"], probs_df["Probability (%)"], color=colors)
    ax.set_xlabel("Confidence (%)")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    for i, v in enumerate(probs_df["Probability (%)"]):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)


def main():
    st.title("🎙️ Speech Emotion Recognition")
    st.caption("Upload an audio clip or record your voice, and the model will predict the emotion.")

    artifacts = load_artifacts()

    if artifacts is None:
        st.error(
            "No trained model found in `outputs/`. Please train a model first:\n\n"
            "```\npython train.py --model cnn_lstm --epochs 60 --augment\n```"
        )
        st.stop()

    model, le, scaler = artifacts

    with st.sidebar:
        st.header("About")
        st.write(
            "This app uses MFCC audio features and a CNN-LSTM deep learning "
            "model (PyTorch) trained on RAVDESS / TESS / EMO-DB to recognize "
            "emotion from speech."
        )
        st.write(f"**Recognized emotions:** {', '.join(le.classes_)}")

    tab_upload, tab_record = st.tabs(["📁 Upload a file", "🎤 Record live"])

    audio_path = None

    with tab_upload:
        uploaded_file = st.file_uploader("Upload a .wav file", type=["wav"])
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.read())
                audio_path = tmp.name
            st.audio(uploaded_file)

    with tab_record:
        recorded = st.audio_input("Record from your microphone")
        if recorded is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(recorded.read())
                audio_path = tmp.name
            st.audio(recorded)

    if audio_path is not None:
        st.divider()
        with st.spinner("Analyzing audio..."):
            try:
                st.pyplot(plot_waveform(audio_path))
                result = predict_emotion(audio_path, model, le, scaler)
                render_result(result)
            except Exception as e:
                st.error(f"Something went wrong while processing this audio: {e}")
            finally:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
    else:
        st.info("Upload a .wav file or record your voice above to get a prediction.")


if __name__ == "__main__":
    main()
