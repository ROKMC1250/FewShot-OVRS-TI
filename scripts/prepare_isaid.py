"""Tile the iSAID train split and index which patches contain each class.

The index is what the support sampler draws from. Support is normally taken from a
held-out part of the validation split, which only needs --index --split val; tiling the
train split additionally requires the DOTA train images.

  python scripts/prepare_isaid.py --index --split val
  python scripts/prepare_isaid.py --tile
  python scripts/prepare_isaid.py --index --split train
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.fewshot import data as D  # noqa: E402

DATA_ROOT = "datasets/isaid"
CONVERTER = "repos/mmsegmentation/tools/dataset_converters/isaid.py"


def tile_train(patch=896, overlap=384):
    """Same tiling as the validation split. The converter must write mode-L labels."""
    cmd = [sys.executable, CONVERTER, os.path.join(DATA_ROOT, "_prep_input"),
           "-o", DATA_ROOT, "--patch_width", str(patch), "--patch_height", str(patch),
           "--overlap_area", str(overlap)]
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=False)


def build_index(split, min_px):
    items = D.list_val_patches(DATA_ROOT, split)
    if not items:
        print(f"[prepare] no {split} tiles; run --tile first")
        return
    cache = f"_{split}_class_index.json"
    idx = D._class_index(DATA_ROOT, split, min_px=min_px, cache_name=cache)
    print(f"[prepare] {split}: {len(items)} tiles, patches per class with at least {min_px}px")
    for c in range(1, D.NUM_CLS):
        n = len(idx.get(c, []))
        print(f"  {c:2d} {D.ISAID_CLASSES[c]:20s} {n:5d}" + ("" if n >= 5 else "   too few for k=5"))
    print(f"  -> {os.path.join(DATA_ROOT, cache)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", action="store_true", help="tile the train images and masks")
    ap.add_argument("--index", action="store_true", help="build the class index")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--min-px", type=int, default=50)
    ap.add_argument("--patch", type=int, default=896)
    ap.add_argument("--overlap", type=int, default=384)
    args = ap.parse_args()
    if args.tile:
        tile_train(args.patch, args.overlap)
    if args.index:
        build_index(args.split, args.min_px)
    if not (args.tile or args.index):
        ap.print_help()


if __name__ == "__main__":
    main()
