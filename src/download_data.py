#!/usr/bin/env python3
"""Download the MLAAD-tiny dataset from Hugging Face.

MLAAD-tiny (Mueller & Schönherr, CC BY-NC 4.0) contains:
  - original/{en,de} : bona-fide human speech (M-AILABS audiobooks / podcasts)
  - fake/{en,de}     : spoofed speech from 64 text-to-speech systems

Usage:
  python src/download_data.py            # full dataset (~4.2 GB)
  python src/download_data.py --subset en  # English only (~3 GB)
  python src/download_data.py --max-per-system 50  # cap files per TTS system
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "mueller91/MLAAD-tiny"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=["full", "en", "de"], default="full")
    parser.add_argument("--max-per-system", type=int, default=None,
                        help="Cap the number of files downloaded per class/system (for quick experiments)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    patterns = ["*.wav", "LICENSE", "NOTICE*", "README.md"]
    if args.subset == "en":
        patterns = ["original/en/*", "fake/en/*"] + patterns[2:]
    elif args.subset == "de":
        patterns = ["original/de/*", "fake/de/*"] + patterns[2:]

    print(f"Downloading {REPO_ID} ({args.subset}) into {DATA_DIR} ...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        allow_patterns=patterns,
        max_workers=4,
    )
    print("Download complete.")

    if args.max_per_system:
        random.seed(args.seed)
        # Group wavs by their parent folder (class / class-lang / system)
        wavs = sorted(DATA_DIR.rglob("*.wav"))
        groups: dict[Path, list[Path]] = {}
        for w in wavs:
            groups.setdefault(w.parent, []).append(w)
        removed = 0
        for parent, files in groups.items():
            if len(files) > args.max_per_system:
                keep = set(random.sample(files, args.max_per_system))
                for f in files:
                    if f not in keep:
                        f.unlink()
                        removed += 1
        print(f"Pruned {removed} files (kept <= {args.max_per_system} per group).")


if __name__ == "__main__":
    main()
