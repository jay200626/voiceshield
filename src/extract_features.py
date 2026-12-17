#!/usr/bin/env python3
"""Extract feature vectors for every WAV in data/ and save them to a table.

Resumable: if the output parquet already exists, files listed there are
skipped — so the script can run alongside an in-progress download and be
re-run to finish the remainder.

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
from features import extract_one  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def label_for(path: Path) -> tuple[int, str, str]:
    """Return (label, class_name, system) for a data/ relative path."""
    rel = path.relative_to(DATA)
    parts = rel.parts  # e.g. ('fake', 'en', 'kokoro', 'x.wav')
    cls = parts[0]  # 'fake' or 'original'
    system = parts[2] if len(parts) > 2 and cls == "fake" else "human"
    if cls == "fake":
        return 1, "fake", system
    return 0, "real", system


def row_for(path: Path, vec: np.ndarray) -> dict:
    label, cls, system = label_for(path)
    rel = path.relative_to(DATA)
    return {
        "path": str(path),
        "label": label,
        "class": cls,
        "system": system,
        "lang": rel.parts[1] if len(rel.parts) > 1 else "en",
        "features": vec.astype(np.float32),
    }


def expand(rows: list[dict]) -> pd.DataFrame:
    mat = np.vstack([r.pop("features") for r in rows])
    df = pd.DataFrame(rows)
    feat = pd.DataFrame(mat, columns=[f"f{i}" for i in range(mat.shape[1])])
    return pd.concat([df.reset_index(drop=True), feat], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", choices=["en", "de", "all"], default="en")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=400, help="checkpoint every N files")
    args = ap.parse_args()

    wavs = sorted(DATA.rglob("*.wav"))
    # ignore huggingface cache temp files
    wavs = [w for w in wavs if ".cache" not in w.parts]
    if args.subset in ("en", "de"):
        wavs = [w for w in wavs if args.subset in w.relative_to(DATA).parts[:2]]

    if not wavs:
        sys.exit(f"No WAV files found under {DATA} — did the download finish?")

    out = Path(args.out) if args.out else DATA / f"features_{args.subset}.parquet"

    done: set[str] = set()
    old_rows: list[pd.DataFrame] = []
    if out.exists():
        prev = pd.read_parquet(out)
        done = set(prev["path"])
        old_rows = [prev]
        print(f"Resume: {len(done)} files already extracted in {out}")

    todo = [w for w in wavs if str(w) not in done]
    print(f"{len(wavs)} wavs found | {len(todo)} to extract -> {out}")
    if not todo:
        print("Nothing to do.")
        return

    t0 = time.time()
    new_rows: list[dict] = []
    n_done = 0

    for start in range(0, len(todo), args.chunk):
        batch = todo[start : start + args.chunk]
        results = Parallel(n_jobs=args.jobs, batch_size=8, verbose=0)(
            delayed(extract_one)(str(w)) for w in batch
        )
        for path, vec in results:
            new_rows.append(row_for(Path(path), vec))
        n_done += len(batch)

        # checkpoint: merge already-expanded old rows with newly expanded ones
        new_df = expand(new_rows)
        if old_rows:
            df = pd.concat([old_rows[0], new_df], ignore_index=True)
        else:
            df = new_df
        tmp = out.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(out)
        old_rows = [df]      # next chunk merges against the updated table
        new_rows = []        # already persisted

        rate = n_done / (time.time() - t0)
        eta = (len(todo) - n_done) / max(rate, 1e-6)
        print(f"  [{n_done}/{len(todo)}] {rate:.1f} files/s | ETA {eta/60:.1f} min", flush=True)

    print(f"Done: {len(todo)} new rows in {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
