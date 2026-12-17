#!/usr/bin/env python3
"""Cross-lingual / out-of-distribution evaluation.

The main model is trained on English clips only. This script evaluates it
on the German split of MLAAD-tiny — languages and speakers the model has
never seen — to measure how well it generalises.

Usage:
  python src/evaluate_ood.py --features data/features_de.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "voiceshield_model.joblib"
RESULTS = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default=str(ROOT / "data" / "features_de.parquet"))
    ap.add_argument("--tag", default="de")
    args = ap.parse_args()

    if not Path(args.features).exists():
        sys.exit(f"{args.features} not found — run extract_features.py --subset de first")
    if not MODEL_PATH.exists():
        sys.exit(f"{MODEL_PATH} not found — train a model first")

    payload = joblib.load(MODEL_PATH)
    df = pd.read_parquet(args.features)
    feat_cols = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
    X = np.nan_to_num(df[feat_cols].to_numpy(dtype=np.float32),
                      nan=0.0, posinf=0.0, neginf=0.0)
    y = df["label"].to_numpy()

    model = payload["model"]
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    metrics = {
        "tag": args.tag,
        "model": payload["model_name"],
        "n_samples": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
    }
    print(json.dumps(metrics, indent=2))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"metrics_ood_{args.tag}.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    # confusion matrix figure
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Oranges")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"OOD test ({args.tag}) — {payload['model_name']}")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_matrix_{args.tag}.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {RESULTS}/metrics_ood_{args.tag}.json, confusion_matrix_{args.tag}.png")


if __name__ == "__main__":
    main()
