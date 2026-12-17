#!/usr/bin/env python3
"""Predict whether a voice clip is real or AI-generated.

Usage:
  python src/predict.py path/to/clip.wav [more.wav ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FeatureExtractor  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "voiceshield_model.joblib"


def load_model():
    payload = joblib.load(MODEL_PATH)
    return payload


def predict_clip(payload: dict, path: str) -> dict:
    """Return verdict dict for one audio file."""
    ex = FeatureExtractor()
    vec = ex.transform_file(path)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)

    # align feature columns to what the model was trained on
    feat_cols = payload["feature_cols"]
    if vec.shape[1] != len(feat_cols):
        # extractor version mismatch — pad/truncate defensively
        fixed = np.zeros((1, len(feat_cols)), dtype=np.float32)
        n = min(vec.shape[1], len(feat_cols))
        fixed[0, :n] = vec[0, :n]
        vec = fixed

    model = payload["model"]
    prob_fake = float(model.predict_proba(vec)[0, 1])
    verdict = "FAKE (AI-generated)" if prob_fake >= 0.5 else "REAL (human)"
    return {
        "path": path,
        "probability_fake": round(prob_fake, 4),
        "verdict": verdict,
        "confidence": round(max(prob_fake, 1 - prob_fake), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="Audio file(s) to analyse")
    ap.add_argument("--model", default=str(MODEL_PATH))
    args = ap.parse_args()

    if not Path(args.model).exists():
        sys.exit(f"Model not found at {args.model}. Train one first: python src/train.py")

    payload = joblib.load(args.model)
    print(f"Model: {payload['model_name']} | test F1={payload['best_metrics']['f1']}\n")

    for f in args.files:
        r = predict_clip(payload, f)
        flag = "🟥" if r["probability_fake"] >= 0.5 else "🟩"
        print(f"{flag} {f}")
        print(f"   verdict    : {r['verdict']}")
        print(f"   P(fake)    : {r['probability_fake']:.1%}")
        print(f"   confidence : {r['confidence']:.1%}\n")


if __name__ == "__main__":
    main()
