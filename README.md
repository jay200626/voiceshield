# 🛡️ VoiceShield — AI Deepfake Voice Detector

> **Detect AI-generated voices before a scammer uses them.**
> Voice-cloning scams ("your son is in trouble, send money", fake bank
> officials, fake OTP calls) are rising across India and the world.
> VoiceShield analyses a voice clip and flags synthetic speech with a
> confidence score.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()
[![librosa](https://img.shields.io/badge/audio-librosa-orange)]()
[![scikit--learn](https://img.shields.io/badge/ML--scikit--learn-green)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)]()

---

## 🎯 Why this project?

Scammers now clone voices from a few seconds of public audio (YouTube,
voice notes, reels). Victims hear a *familiar voice* and comply. This
project builds a detector that separates **real human speech** from
**TTS/voice-converted speech** using interpretable audio signal features.

## ✨ Features

- 🔊 Upload any WAV/MP3/M4A clip → instant **REAL vs FAKE** verdict + probability
- 📊 Trained and evaluated on **MLAAD-tiny**: 64 different TTS systems vs. real audiobook speech
- 🔍 **Per-TTS catch-rate analysis** — shows which generators are hardest to catch
- 🌍 **Cross-lingual generalisation test**: trained on English, evaluated on unseen German clips
- ⚡ Lightweight: classical ML on engineered audio features — runs on CPU in milliseconds, no GPU needed
- 🧪 Reproducible pipeline: download → extract → train → serve, all scripted

## 📁 Project structure

```
voiceshield/
├── app.py                     # Gradio web demo
├── src/
│   ├── download_data.py       # Fetch MLAAD-tiny from Hugging Face
│   ├── features.py            # Audio feature extraction (MFCC, spectral, pitch…)
│   ├── extract_features.py    # Batch feature extraction → parquet
│   ├── train.py               # Train & evaluate classifiers, save best model
│   └── predict.py             # CLI inference
├── tests/test_smoke.py        # Sanity tests
├── models/                    # Trained model (joblib)
├── results/                   # Metrics, confusion matrix, ROC, per-TTS table
├── requirements.txt
└── LICENSE
```

## 🚀 Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (~4.2 GB, MLAAD-tiny from Hugging Face)
python src/download_data.py

# 3. Extract features (~20 min on 2 CPU cores)
python src/extract_features.py --subset en

# 4. Train & evaluate
python src/train.py

# 5. Launch the web demo
python app.py                 # → http://localhost:7860
```

Classify a file from the terminal:

```bash
python src/predict.py my_call_recording.wav
```

## 🧠 How it works

| Stage | What happens |
|---|---|
| **Preprocess** | Resample to 16 kHz, trim silence, cap at 10 s, peak-normalise |
| **Features** (943 dims) | MFCC + Δ + ΔΔ · log-mel · spectral centroid/bandwidth/rolloff/flatness/contrast · ZCR · pitch (YIN) mean + **jitter** · voiced ratio · high-frequency artefact ratio · chroma · tonal centroid — each reduced to mean/std/min/max/median/skew |
| **Classify** | Logistic Regression, Random Forest, HistGradientBoosting compared; best by F1 is saved |
| **Explain** | Confusion matrix, ROC, per-TTS catch rate |

**Why these features?** Neural vocoders leave subtle fingerprints: unnaturally
smooth pitch contours (low jitter), missing high-frequency detail or
banding artefacts, over-regular spectral envelopes. These cues are exactly
what the feature set targets — and they're *interpretable*, unlike a
black-box end-to-end net.

## 📈 Results

**English test set** (2,494 held-out clips, stratified 80/20, seed=42):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 96.9% | 97.5% | 96.4% | 0.969 | 0.994 |
| Random Forest (300 trees) | 97.2% | 98.3% | 96.3% | 0.972 | 0.994 |
| **HistGradientBoosting** ⭐ | **98.4%** | **99.8%** | **97.0%** | **0.984** | **0.997** |

*Training: 9,976 clips · 943 features · CPU-only, ~100 s total.*

![Confusion matrix](results/confusion_matrix.png)
![ROC curve](results/roc_curve.png)

**Per-TTS catch rate** (hardest generators on the English test set):

| TTS system | Catch rate |
|---|---|
| griffin_lim *(classical, non-neural)* | 5.9% |
| Index-TTS-2.0 | 52.6% |
| Spark-TTS-0.5B | 79.2% |
| VoxCPM-0.5B | 87.5% |
| … 59 other systems | ≥ 92.9% |

> **Insight:** modern *neural* vocoders are caught ~95%+ of the time, but
> `griffin_lim` — a classical signal-processing synthesiser — mostly slips
> through. The model has learned *neural-vocoder artefacts*, not "synthetic
> in general". A great reminder that detectors must be re-evaluated as TTS
> technology changes.

**Cross-lingual generalisation** (train EN → test DE, 2,820 unseen German clips):

| Metric | English test | German test (OOD) |
|---|---|---|
| Accuracy | 98.4% | 88.1% |
| F1 | 0.984 | 0.893 |
| ROC-AUC | 0.997 | 0.934 |

The 10-point drop is expected: different language, different speakers,
different recording conditions — yet recall stays high (93.3%), meaning
fake German voices are still caught; most OOD errors are real voices
falsely flagged.

## 📊 Dataset

[MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny) (Mueller &
Schönherr) — a compact, education-focused subset of MLAAD:

| Split | Content | Files |
|---|---|---|
| `original/en` | Real human speech (M-AILABS audiobooks) | 6,070 |
| `fake/en` | Speech from **64 TTS systems** | 6,400 |
| `original/de` + `fake/de` | German — held out for cross-lingual test | 2,820 |

Licence: dataset CC BY-NC 4.0 (non-commercial / research) — see `data/LICENSE`.
Code in this repo: MIT.

## 🛣️ Roadmap

- [ ] Real-time call-audio stream analysis
- [ ] Phone-recording (noisy, telephony codec) fine-tuning
- [ ] Explainable top-feature highlighting per clip
- [ ] Browser extension for voice-note scanning

## ⚠️ Disclaimer

VoiceShield is an **educational demonstration**. No detector is perfect —
never rely on a single signal for identity verification. The golden rule
for scams still holds: **never share OTPs, PINs or money based on a voice
call alone; verify through a known number or video call.**

## 📜 Citation

```bibtex
@misc{voiceshield2026,
  title  = {VoiceShield: AI Deepfake Voice Detector},
  year   = {2026},
  note   = {Built on the MLAAD-tiny dataset}
}
```
