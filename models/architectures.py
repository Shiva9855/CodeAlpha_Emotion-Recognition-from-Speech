"""
architectures.py (PyTorch)
----------------------------
Three model options for Speech Emotion Recognition. All expect input
shaped (batch, time_steps, n_mfcc) and output logits over num_classes.

  CNNModel      - 1D CNN over the MFCC sequence
  LSTMModel     - Bidirectional LSTM over the MFCC sequence
  CNNLSTMModel  - CNN feature extractor + BiLSTM (recommended, usually best)
"""

import torch
import torch.nn as nn


class CNNModel(nn.Module):
    def __init__(self, n_mfcc, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mfcc, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.3),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.3),

            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(128, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


class LSTMModel(nn.Module):
    def __init__(self, n_mfcc, num_classes):
        super().__init__()
        self.lstm1 = nn.LSTM(n_mfcc, 128, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(256, 64, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, (h_n, _) = self.lstm2(x)
        x = self.drop2(x)
        last = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.classifier(last)


class CNNLSTMModel(nn.Module):
    def __init__(self, n_mfcc, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mfcc, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.3),

            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.3),
        )
        self.lstm1 = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(256, 64, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, (h_n, _) = self.lstm2(x)
        x = self.drop2(x)
        last = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.classifier(last)


MODEL_REGISTRY = {"cnn": CNNModel, "lstm": LSTMModel, "cnn_lstm": CNNLSTMModel}


def get_model(model_name, n_mfcc, num_classes):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](n_mfcc, num_classes)
