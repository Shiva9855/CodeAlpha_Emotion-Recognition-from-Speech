"""
train.py (PyTorch)
--------------------
End-to-end training pipeline for Speech Emotion Recognition.

Usage:
    python train.py --model cnn_lstm --epochs 60 --augment
"""

import os
import argparse
import pickle
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config
from utils.dataset_loader import load_all_datasets
from utils.feature_extraction import extract_features_sequence
from models.architectures import get_model


class SERDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_dataset(df, augment=False):
    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        try:
            feat = extract_features_sequence(row["path"])
            X.append(feat)
            y.append(row["emotion"])

            if augment:
                for aug_type in ["noise", "pitch", "stretch"]:
                    feat_aug = extract_features_sequence(row["path"], augment=aug_type)
                    X.append(feat_aug)
                    y.append(row["emotion"])
        except Exception as e:
            print(f"Skipping {row['path']}: {e}")

    return np.array(X), np.array(y)


def scale_features(X_train, X_test):
    n_tr, t_steps, n_mfcc = X_train.shape
    n_te = X_test.shape[0]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_mfcc)).reshape(n_tr, t_steps, n_mfcc)
    X_test_scaled = scaler.transform(X_test.reshape(-1, n_mfcc)).reshape(n_te, t_steps, n_mfcc)

    return X_train_scaled, X_test_scaled, scaler


def plot_history(train_losses, val_losses, train_accs, val_accs, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(train_accs, label="train"); axes[0].plot(val_accs, label="val")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(train_losses, label="train"); axes[1].plot(val_losses, label="val")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(out_path); plt.close()


def run_epoch(model, loader, criterion, optimizer, device, train_mode=True):
    model.train() if train_mode else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            if train_mode:
                optimizer.zero_grad()

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            if train_mode:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            correct += (torch.argmax(outputs, dim=1) == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def main(args):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading dataset metadata...")
    df = load_all_datasets(
        ravdess_dir=config.RAVDESS_DIR,
        tess_dir=config.TESS_DIR,
        emodb_dir=config.EMODB_DIR,
    )
    print(f"Total files found: {len(df)}")
    print(df["emotion"].value_counts())

    if os.path.exists(config.FEATURES_CACHE) and not args.force_extract:
        print("Loading cached features...")
        cache = np.load(config.FEATURES_CACHE, allow_pickle=True)
        X, y = cache["X"], cache["y"]
    else:
        print("Extracting features (this may take a while)...")
        X, y = build_dataset(df, augment=args.augment)
        np.savez(config.FEATURES_CACHE, X=X, y=y)

    print(f"Feature matrix shape: {X.shape}")

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_
    num_classes = len(class_names)
    print(f"Classes: {list(class_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_encoded,
    )

    X_train, X_test, scaler = scale_features(X_train, X_test)

    train_loader = DataLoader(SERDataset(X_train, y_train), batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(SERDataset(X_test, y_test), batch_size=config.BATCH_SIZE, shuffle=False)

    n_mfcc = X_train.shape[2]
    model = get_model(args.model, n_mfcc, num_classes).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 10
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, test_loader, criterion, optimizer, device, False)
        scheduler.step(val_loss)

        train_losses.append(train_loss); val_losses.append(val_loss)
        train_accs.append(train_acc); val_accs.append(val_acc)

        print(f"Epoch {epoch}/{args.epochs} - train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} "
              f"- val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), config.MODEL_PATH)
            print(f"  -> val_accuracy improved to {val_acc:.4f}, model saved")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load(config.MODEL_PATH))
    model.eval()

    all_preds, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch.to(device))
            all_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            all_true.extend(y_batch.numpy())

    print("\nClassification Report:")
    print(classification_report(all_true, all_preds, target_names=class_names))

    plot_history(train_losses, val_losses, train_accs, val_accs,
                 os.path.join(config.OUTPUT_DIR, "training_history.png"))
    plot_confusion_matrix(all_true, all_preds, class_names,
                           os.path.join(config.OUTPUT_DIR, "confusion_matrix.png"))

    with open(config.ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(config.MODEL_META_PATH, "wb") as f:
        pickle.dump({"model_name": args.model, "n_mfcc": n_mfcc, "num_classes": num_classes}, f)

    print(f"\nModel saved to: {config.MODEL_PATH}")
    print(f"Label encoder saved to: {config.ENCODER_PATH}")
    print(f"Scaler saved to: {config.SCALER_PATH}")
    print(f"Plots saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Speech Emotion Recognition model (PyTorch)")
    parser.add_argument("--model", type=str, default="cnn_lstm", choices=["cnn", "lstm", "cnn_lstm"])
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    args = parser.parse_args()

    main(args)
