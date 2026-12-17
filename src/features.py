"""Audio feature extraction for deepfake voice detection.

The feature set follows the signal-processing anti-spoofing literature:
  * MFCCs (+ delta, delta-delta)      — vocal-tract envelope dynamics
  * Log-mel spectrogram statistics    — broad spectral shape
  * Spectral shape features           — centroid, bandwidth, rolloff, contrast,
                                        flatness, zero-crossing rate
  * Pitch (f0) statistics via PYIN    — TTS often has unnaturally smooth
                                        or jitter-free pitch contours
  * High-frequency artefact ratio     — neural vocoders leave energy
                                        fingerprints in the upper band
  * Chroma & tonal centroid stats     — harmony/prosody regularity

Every sequence is reduced to fixed-length statistics (mean/std/min/max/…)
so each clip becomes one feature vector usable by classical ML models.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import librosa

warnings.filterwarnings("ignore", category=UserWarning)

SAMPLE_RATE = 16_000
N_MFCC = 20
N_MELS = 64
MAX_SECONDS = 10.0  # cap long clips for speed

# names of the statistical aggregations applied to every sequence feature
STATS = ("mean", "std", "min", "max", "median", "skew")


def _stats(x: np.ndarray) -> np.ndarray:
    """Reduce a 1-D feature sequence to fixed-length statistics."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.zeros(len(STATS), dtype=np.float64)
    # population skewness (cheap, robust)
    m = x.mean()
    s = x.std()
    skew = 0.0 if s < 1e-12 else float(((x - m) ** 3).mean() / s**3)
    return np.array(
        [x.mean(), x.std(), x.min(), x.max(), np.median(x), skew],
        dtype=np.float64,
    )


def _block_stats(mat: np.ndarray) -> np.ndarray:
    """Apply _stats row-wise to a (n_features, n_frames) matrix -> flat vector."""
    return np.concatenate([_stats(row) for row in mat])


@dataclass
class FeatureExtractor:
    """Extracts a fixed-length feature vector from a waveform."""

    feature_names: list[str] = field(default_factory=list)

    def transform(self, y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        if y.ndim > 1:
            y = y.mean(axis=1)
        y = y.astype(np.float32)

        # trim silence, cap length
        y, _ = librosa.effects.trim(y, top_db=30)
        max_len = int(MAX_SECONDS * sr)
        if y.shape[0] > max_len:
            y = y[:max_len]
        if y.shape[0] < sr // 4:  # too short to be meaningful
            y = np.pad(y, (0, sr // 4 - y.shape[0]))
        # normalise amplitude (codec/volume must not leak into the model)
        peak = np.max(np.abs(y)) + 1e-9
        y = y / peak

        parts: list[np.ndarray] = []
        names: list[str] = []

        def add(prefix: str, mat: np.ndarray) -> None:
            vec = _block_stats(mat)
            parts.append(vec)
            for i in range(mat.shape[0]):
                for s in STATS:
                    names.append(f"{prefix}_{i}_{s}")

        # --- MFCC + deltas ---
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        add("mfcc", mfcc)
        delta = librosa.feature.delta(mfcc, order=1)
        add("mfccd", delta)
        delta2 = librosa.feature.delta(mfcc, order=2)
        add("mfccdd", delta2)

        # --- log-mel ---
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
        logmel = librosa.power_to_db(mel, ref=np.max)
        add("logmel", logmel)

        # --- spectral shape ---
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        for name, seq in (
            ("centroid", centroid),
            ("bandwidth", bandwidth),
            ("rolloff", rolloff),
            ("flatness", flatness),
            ("zcr", zcr),
        ):
            parts.append(_stats(seq))
            names.extend(f"{name}_{s}" for s in STATS)
        add("contrast", contrast)

        # --- pitch dynamics (fast YIN on a 3s excerpt) ---
        excerpt = y[: 3 * sr]
        try:
            f0 = librosa.yin(
                excerpt,
                fmin=librosa.note_to_hz("C2"),
                fmax=librosa.note_to_hz("C7"),
                sr=sr,
                frame_length=2048,
            )
            # YIN returns an estimate per frame; gate on plausibility + energy
            rms = librosa.feature.rms(y=excerpt, frame_length=2048)[0]
            n = min(f0.size, rms.size)
            f0, rms = f0[:n], rms[:n]
            voiced = (f0 > 60) & (f0 < 500) & (rms > np.percentile(rms, 25))
            f0v = f0[voiced]
            if f0v.size > 5:
                jitter = np.abs(np.diff(f0v)) / (f0v[:-1] + 1e-9)
                parts.append(_stats(f0v))
                names.extend(f"f0_{s}" for s in STATS)
                parts.append(_stats(jitter))
                names.extend(f"f0jitter_{s}" for s in STATS)
                parts.append(np.array([voiced.mean()]))
                names.append("voiced_ratio_mean")
            else:
                parts.append(np.zeros(len(STATS) * 2 + 1))
                names.extend([f"f0_{s}" for s in STATS])
                names.extend([f"f0jitter_{s}" for s in STATS])
                names.append("voiced_ratio_mean")
        except Exception:
            parts.append(np.zeros(len(STATS) * 2 + 1))
            names.extend([f"f0_{s}" for s in STATS])
            names.extend([f"f0jitter_{s}" for s in STATS])
            names.append("voiced_ratio_mean")

        # --- high-frequency artefact ratio (vocoder fingerprints) ---
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        total = S.sum(axis=0) + 1e-9
        hf_mask = freqs >= sr * 0.4  # >= 6.4 kHz @ 16 kHz
        hf_ratio = S[hf_mask].sum(axis=0) / total
        parts.append(_stats(hf_ratio))
        names.extend(f"hfratio_{s}" for s in STATS)

        # --- chroma & tonal centroid (reuse chroma_stft, skip the slow CQT) ---
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        add("chroma", chroma)
        tonnetz = librosa.feature.tonnetz(chroma=chroma)
        add("tonnetz", tonnetz)

        vec = np.concatenate(parts)
        if len(names) != vec.shape[0]:  # sanity: names must match vector
            names = [f"f{i}" for i in range(vec.shape[0])]
        if not self.feature_names:
            self.feature_names = names
        return vec

    def transform_file(self, path: str) -> np.ndarray:
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return self.transform(y, sr)


def extract_one(path: str) -> tuple[str, np.ndarray]:
    """Worker helper: extract features from one file (picklable)."""
    ex = FeatureExtractor()
    vec = ex.transform_file(path)
    return path, vec
