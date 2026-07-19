# CodeAlpha_Emotion-Recognition-from-Speech
Speech Emotion Recognition system using MFCC audio features and a CNN-LSTM deep learning model (PyTorch) trained on RAVDESS, TESS, and EMO-DB datasets to classify 7 emotions from speech. Includes a Streamlit web app for live microphone/audio-file testing with real-time confidence visualization.


# 🎙️ Speech Emotion Recognition (SER)

Recognize human emotion from speech using deep learning — trained on **RAVDESS**, **TESS**, and **EMO-DB**, with a live **Streamlit web app** for real-time testing.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN--LSTM-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

---

## ✨ Features

- 🎧 **MFCC-based feature extraction** (+ chroma, mel-spectrogram, ZCR, RMSE)
- 🧠 Three selectable architectures: **CNN**, **LSTM**, and **CNN-LSTM hybrid** (recommended)
- 📊 Trained on **RAVDESS**, **TESS**, and **EMO-DB** — merged into 7 unified emotions
- 🔊 Data augmentation (noise injection, pitch shift, time stretch) for better generalization
- 🌐 **Streamlit web app** — upload a `.wav` or record live from your browser mic, get instant predictions
- 💻 CLI tools for training, single-file prediction, and interactive terminal testing
- 🔥 Built on **PyTorch** — installs cleanly even on the newest Python versions

---

## 🎯 Recognized Emotions

`neutral` · `happy` · `sad` · `angry` · `fear` · `disgust` · `surprise`

---

## 📁 Project Structure

```
ser_project/
├── app.py                     # Streamlit web app
├── train.py                   # Training pipeline
├── predict.py                 # Single-file CLI prediction
├── predict_interactive.py     # Interactive terminal menu
├── config.py                  # Paths & hyperparameters
├── requirements.txt
├── utils/
│   ├── dataset_loader.py       # Parses RAVDESS/TESS/EMO-DB filenames → labels
│   └── feature_extraction.py   # MFCC/chroma/mel/ZCR/RMSE extraction
└── models/
    └── architectures.py        # CNN, LSTM, CNN-LSTM (PyTorch)
```

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
```

### 2. Download the datasets

| Dataset | Link |
|---|---|
| RAVDESS | [zenodo.org/record/1188976](https://zenodo.org/record/1188976) |
| TESS | [tspace.library.utoronto.ca](https://tspace.library.utoronto.ca/handle/1807/24487) |
| EMO-DB | [emodb.bilderbar.info](http://emodb.bilderbar.info/) |

Place them like this (any subset works — missing folders are skipped):

```
data/
├── RAVDESS/Actor_01/03-01-05-01-01-01-01.wav
├── TESS/OAF_angry/OAF_back_angry.wav
└── EMODB/03a01Fa.wav
```

### 3. Train

```bash
python train.py --model cnn_lstm --epochs 60 --augment
```

| Flag | Description |
|---|---|
| `--model` | `cnn`, `lstm`, or `cnn_lstm` (default) |
| `--epochs` | number of training epochs |
| `--augment` | apply noise/pitch/stretch augmentation |
| `--force_extract` | re-extract features even if cached |

Outputs (model, scaler, label encoder, plots) are saved to `outputs/`.

### 4. Test it

**🌐 Web app (recommended):**
```bash
streamlit run app.py
```
Upload an audio file or record live from your microphone, and see the predicted emotion with a confidence chart.

**💻 Terminal:**
```bash
python predict_interactive.py
```

**⚡ Single command:**
```bash
python predict.py --file path/to/clip.wav
```

---

## 🧠 Model Architecture

The default **CNN-LSTM hybrid** works like this:

```
MFCC sequence → Conv1D layers (spectral patterns) → BiLSTM layers (temporal dynamics) → Dense → Softmax
```

CNN layers capture local spectral patterns per frame, while LSTM layers model how those patterns evolve over the utterance — this combination generally outperforms either architecture alone for speech emotion recognition.

---

## 📊 Results

After training, check `outputs/training_history.png` and `outputs/confusion_matrix.png` for accuracy/loss curves and per-class performance. Common confusion pairs to watch for: `neutral`/`calm`-derived classes and `fear`/`surprise`.

---

## ⚠️ Notes

- Training uses **only the public datasets** (no personal voice data required), keeping the model speaker-independent.
- These datasets are relatively small — `--augment` is recommended to reduce overfitting.
- For a stricter evaluation, consider splitting train/test by speaker ID rather than randomly by sample.

---

## 📄 License

MIT — feel free to use, modify, and share.

## 🙏 Acknowledgements

- [RAVDESS](https://zenodo.org/record/1188976) — Ryerson Audio-Visual Database of Emotional Speech and Song
- [TESS](https://tspace.library.utoronto.ca/handle/1807/24487) — Toronto Emotional Speech Set
- [EMO-DB](http://emodb.bilderbar.info/) — Berlin Database of Emotional Speech
