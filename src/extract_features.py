#!/usr/bin/env python3
"""Extract feature vectors for every WAV in data/ and save them to a table.

Output: data/features_en.parquet (or features_<subset>.parquet)

Usage:
  python src/extract_features.py --subset en
  python src/extract_features.py --subset de --out data/features_de.parquet
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FeatureExtractor, extract_one  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def label_for(path: Path) -> tuple[int, str, str]:
    """Return (label, class_name, system) for a data/ relative path."""
    rel = path.relative_to(DATA)
    parts = rel.parts  # e.g. ('fake', 'en', 'kokoro', 'x.wav')
    cls = parts[0]  # 'fake' or 'original'
    lang = parts[1] if len(parts) > 1 else "en"
    system = parts[2] if len(parts) > 2 and cls == "fake" else "human"
    if cls == "fake":
        return 1, "fake", system
    return 0, "real", system


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", choices=["en", "de", "all"], default="en")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    if args.subset == "all":
        wavs = sorted(DATA.rglob("*.wav"))
    else:
        wavs = sorted(DATA.rglob("*.wav"))
        wavs = [w for w in wavs if args.subset in w.relative_to(DATA).parts[:2]]

    if not wavs:
        sys.exit(f"No WAV files found under {DATA} — did the download finish?")

    out = Path(args.out) if args.out else DATA / f"features_{args.subset}.parquet"
    print(f"Extracting features from {len(wavs)} files -> {out}")

    t0 = time.time()
    results = Parallel(n_jobs=args.jobs, batch_size=8, verbose=5)(
        delayed(extract_one)(str(w)) for w in wavs
    )

    rows = []
    n_features = None
    for path, vec in results:
        p = Path(path)
        label, cls, system = label_for(p)
        if n_features is None:
            n_features = vec.shape[0]
        rows.append(
            {
                "path": path,
                "label": label,
                "class": cls,
                "system": system,
                "lang": p.relative_to(DATA).parts[1] if len(p.relative_to(DATA).parts) > 1 else "en",
                "features": vec.astype(np.float32),
            }
        )

    df = pd.DataFrame(rows)
    # expand vectors into named columns
    n = len(df)
    mat = np.vstack(df["features"].to_numpy())
    ex = FeatureExtractor()
    # feature names from a fresh extractor run on the first file
    _, names_probe = extract_one(str(wavs[0]))
    cols = [f"f{i}" for i in range(mat.shape[1])]
    feat_df = pd.DataFrame(mat, columns=cols)
    df = pd.concat([df.drop(columns=["features"]).reset_index(drop=True), feat_df], axis=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(
        f"Done: {n} rows x {mat.shape[1]} features in {time.time()-t0:.1f}s "
        f"-> {out}"
    )


if __name__ == "__main__":
    main()
