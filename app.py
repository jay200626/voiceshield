#!/usr/bin/env python3
"""VoiceShield — Gradio demo.

Upload a voice clip (WAV/MP3/…) and get a real-vs-AI verdict with a
confidence score.

Run:
  python app.py            # http://localhost:7860
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import FeatureExtractor  # noqa: E402

MODEL_PATH = ROOT / "models" / "voiceshield_model.joblib"

if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model not found at {MODEL_PATH}.\n"
        "Train it first:\n"
        "  python src/download_data.py\n"
        "  python src/extract_features.py\n"
        "  python src/train.py"
    )

payload = joblib.load(MODEL_PATH)
MODEL = payload["model"]
FEATURE_COLS = payload["feature_cols"]
MODEL_NAME = payload["model_name"]
BEST = payload["best_metrics"]
_EXTRACTOR = FeatureExtractor()

CSS = """
.verdict-real { color: #16a34a; font-weight: 700; }
.verdict-fake { color: #dc2626; font-weight: 700; }
"""


def analyse(audio: tuple | str | None) -> tuple[str, float, str]:
    if audio is None:
        return "Upload a clip to analyse.", 0.0, ""

    # gradio may pass (sample_rate, np.ndarray) or a filepath
    if isinstance(audio, tuple):
        sr, data = audio
        if isinstance(data, np.ndarray):
            if data.ndim > 1:
                data = data.mean(axis=1)
            y = data.astype(np.float32)
            if y.max() > 1.5:  # int PCM
                y = y / (np.max(np.abs(y)) + 1e-9)
            vec = _EXTRACTOR.transform(y, sr)
        else:  # pragma: no cover
            vec = _EXTRACTOR.transform_file(str(data))
    else:
        vec = _EXTRACTOR.transform_file(str(audio))

    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)
    if vec.shape[1] != len(FEATURE_COLS):
        fixed = np.zeros((1, len(FEATURE_COLS)), dtype=np.float32)
        n = min(vec.shape[1], len(FEATURE_COLS))
        fixed[0, :n] = vec[0, :n]
        vec = fixed

    p_fake = float(MODEL.predict_proba(vec)[0, 1])
    is_fake = p_fake >= 0.5

    if is_fake:
        verdict = "🟥 LIKELY AI-GENERATED VOICE"
        css = "verdict-fake"
        advice = (
            "⚠️ Treat this voice with suspicion. AI-cloned voices are used in "
            "\"family in trouble\", fake-bank-official and OTP-share scams. "
            "Verify through a known phone number or video call before acting."
        )
    else:
        verdict = "🟩 LIKELY A REAL HUMAN VOICE"
        css = "verdict-real"
        advice = (
            "✅ No strong synthetic-speech artefacts detected. Still never "
            "share OTPs/PINs based on a voice call alone — voice alone is "
            "not proof of identity."
        )

    conf = max(p_fake, 1 - p_fake)
    html = f'<p class="{css}" style="font-size:1.4em">{verdict}</p>'
    details = (
        f"**P(fake) = {p_fake:.1%}** · confidence **{conf:.1%}**\n\n"
        f"Model: `{MODEL_NAME}` · test F1 = {BEST['f1']:.3f}, "
        f"ROC-AUC = {BEST['roc_auc']:.3f}\n\n{advice}"
    )
    return html, p_fake, details


with gr.Blocks(title="VoiceShield — Deepfake Voice Detector", css=CSS) as demo:
    gr.Markdown(
        """
        # 🛡️ VoiceShield — AI Deepfake Voice Detector
        Upload a voice recording (call recording snippet, voice note, etc.).
        The model flags synthetic/AI-generated speech — the kind used in
        **voice-cloning scams**.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            audio_in = gr.Audio(type="filepath", label="Voice clip (WAV / MP3 / M4A)")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column(scale=1):
            verdict_html = gr.HTML()
            prob_slider = gr.Slider(0, 1, value=0, step=0.001,
                                    label="P(fake)", interactive=False)
            details_md = gr.Markdown()

    btn.click(analyse, inputs=audio_in, outputs=[verdict_html, prob_slider, details_md])
    audio_in.change(analyse, inputs=audio_in, outputs=[verdict_html, prob_slider, details_md])

    gr.Markdown(
        """
        ---
        **How it works:** MFCC + delta + log-mel + spectral-shape + pitch-jitter
        + high-frequency-artefact statistics → classical ML classifier.
        Trained on [MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny)
        (64 TTS systems vs. real audiobook speech).
        *For education/demo only — not a substitute for verification.*
        """
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False)
