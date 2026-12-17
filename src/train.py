#!/usr/bin/env python3
"""Train and evaluate deepfake voice detectors.

Reads a features parquet, trains several classifiers with a stratified
split, reports metrics, saves the best model + evaluation artefacts.

Usage:
  python src/train.py --features data/features_en.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def evaluate(name, y_true, y_pred, y_prob) -> dict:
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def plot_confusion(y_true, y_pred, path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default=str(ROOT / "data" / "features_en.parquet"))
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.features)
    print(f"Loaded {len(df)} samples | real={sum(df.label==0)} fake={sum(df.label==1)}")

    feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    # replace any NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index.to_numpy(), test_size=args.test_size,
        random_state=args.seed, stratify=y,
    )
    print(f"Train {len(y_tr)} / Test {len(y_te)}")

    candidates = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=args.seed, min_samples_leaf=2
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=args.seed
        ),
    }

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    metrics, trained = [], {}
    t0 = time.time()
    for name, model in candidates.items():
        print(f"\n--- {name} ---")
        t = time.time()
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        m = evaluate(name, y_te, pred, prob)
        m["train_seconds"] = round(time.time() - t, 1)
        metrics.append(m)
        trained[name] = model
        print(m)

    # pick best by F1
    best = max(metrics, key=lambda m: m["f1"])
    best_name = best["model"]
    best_model = trained[best_name]
    print(f"\n>>> Best model: {best_name} (F1={best['f1']}, AUC={best['roc_auc']})")

    # plots
    prob = best_model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    plot_confusion(y_te, pred, RESULTS / "confusion_matrix.png",
                   f"VoiceShield — {best_name} (EN test)")
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_te, prob, ax=ax, name=best_name)
    ax.set_title("ROC — deepfake vs real voice")
    fig.tight_layout()
    fig.savefig(RESULTS / "roc_curve.png", dpi=150)
    plt.close(fig)

    # per-system breakdown (how well do we catch each TTS?)
    test_df = df.loc[idx_te].copy()
    test_df["pred"] = pred
    per_sys = (
        test_df.groupby("system")["label"]
        .agg(n="count", recall=lambda s: (s == 1).mean())  # placeholder
        .reset_index()
    )
    # actual fake-catch rate per system
    fake_mask = test_df["label"] == 1
    catch = (
        test_df[fake_mask].groupby("system")["pred"]
        .agg(n="count", caught="sum")
        .reset_index()
    )
    catch["catch_rate"] = (catch["caught"] / catch["n"]).round(3)
    catch = catch.sort_values("catch_rate")
    catch.to_csv(RESULTS / "per_tts_catch_rate.csv", index=False)

    # save artefacts
    payload = {
        "model_name": best_name,
        "model": best_model,
        "feature_cols": feat_cols,
        "metrics_all": metrics,
        "best_metrics": best,
        "train_samples": int(len(y_tr)),
        "test_samples": int(len(y_te)),
        "seed": args.seed,
    }
    joblib.dump(payload, MODELS / "voiceshield_model.joblib")
    with open(RESULTS / "metrics.json", "w") as fh:
        json.dump({"all": metrics, "best": best}, fh, indent=2)

    print(f"\nSaved model -> {MODELS/'voiceshield_model.joblib'}")
    print(f"Saved metrics -> {RESULTS/'metrics.json'}")
    print(f"Total training time: {time.time()-t0:.1f}s")
    print("\nWeakest TTS systems (lowest catch rate):")
    print(catch.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
