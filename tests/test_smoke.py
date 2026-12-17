"""Smoke tests: feature extraction sanity + model inference consistency.

Run: python -m pytest tests/ -q   (or plain: python tests/test_smoke.py)
"""
from __future__ import annotations

import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import FeatureExtractor  # noqa: E402


def make_sine_wav(path: Path, freq: float = 220.0, seconds: float = 1.0, sr: int = 16000):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    y = 0.5 * np.sin(2 * np.pi * freq * t)
    pcm = (y * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_feature_vector_is_finite_and_fixed_dim():
    ex1, ex2 = FeatureExtractor(), FeatureExtractor()
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.wav", Path(td) / "b.wav"
        make_sine_wav(a, freq=220)
        make_sine_wav(b, freq=880, seconds=0.5)
        v1, v2 = ex1.transform_file(str(a)), ex2.transform_file(str(b))
    assert v1.shape == v2.shape, "feature dim must be constant across files"
    assert np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))
    assert v1.shape[0] > 100, "expected a rich feature vector"


def test_prediction_module_if_model_exists():
    model_path = ROOT / "models" / "voiceshield_model.joblib"
    if not model_path.exists():
        print("model not trained yet — skipping prediction test")
        return
    import joblib
    from predict import predict_clip

    payload = joblib.load(model_path)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "sine.wav"
        make_sine_wav(f, freq=300)
        r = predict_clip(payload, str(f))
    assert 0.0 <= r["probability_fake"] <= 1.0
    assert r["verdict"] in ("FAKE (AI-generated)", "REAL (human)")


if __name__ == "__main__":
    test_feature_vector_is_finite_and_fixed_dim()
    print("test_feature_vector_is_finite_and_fixed_dim OK")
    test_prediction_module_if_model_exists()
    print("test_prediction_module_if_model_exists OK")
    print("ALL SMOKE TESTS PASSED")
