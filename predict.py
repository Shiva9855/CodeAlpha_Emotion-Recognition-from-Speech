"""
predict.py
-----------
Run inference on a single audio file using the trained PyTorch model.

Usage:
    python predict.py --file path/to/audio.wav
"""

import argparse
import pickle
import numpy as np
import torch

import config
from utils.feature_extraction import extract_features_sequence
from models.architectures import get_model


def load_artifacts():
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict emotion from an audio file")
    parser.add_argument("--file", type=str, required=True)
    args = parser.parse_args()

    model, le, scaler = load_artifacts()
    result = predict_emotion(args.file, model, le, scaler)

    print(f"\nFile: {args.file}")
    print(f"Predicted emotion: {result['predicted_emotion']} (confidence: {result['confidence']*100:.2f}%)")
    print("\nAll class probabilities:")
    for cls, p in sorted(result["all_probabilities"].items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:10s}: {p*100:5.2f}%")
