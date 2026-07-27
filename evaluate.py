#!/usr/bin/env python
"""Evaluate one method on one dataset and report IoU over the full vocabulary.

  python evaluate.py --method zero_shot --dataset isaid --gpus 0,1,2,3
  python evaluate.py --method ti --dataset isaid --fold w10 --shots 5 --seed 0 --gpus 0,1,2,3
  python evaluate.py --method ti --dataset potsdam --shots 5 --seed 0 --gpus 0,1,2,3

The evaluation split is sharded over the given GPUs and the per-shard areas are summed,
which is identical to running the split on one GPU.

On iSAID the text channels of the classes left on their names are the same in every run,
so caching them once per enrollment set gives roughly a threefold speedup. That pass is
also a full zero-shot evaluation, so it doubles as a check on the setup:

  python evaluate.py --dataset isaid --fold w10 --build-cache --gpus 0,1,2,3
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from src.fewshot import data as D
from src.fewshot import launch
from src.fewshot.datasets_generic import REGISTRY, eval_patch_count

METHODS = ["zero_shot", "ti"]
NO_SUPPORT = {"zero_shot"}
SEEN_CACHE = "results/isaid/_seen_cache"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="ti", choices=METHODS)
    ap.add_argument("--dataset", default="isaid", choices=["isaid", *sorted(REGISTRY)])
    ap.add_argument("--fold", default="w10", help="iSAID enrollment set: w10 | w15 | w20 | none")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", default="0", help='e.g. "0,1,2"')
    ap.add_argument("--tokens", default=None,
                    help="token file (default: what train.py wrote for the same axes)")
    ap.add_argument("--config", default=None, help="default configs/fewshot/<method>.yaml")
    ap.add_argument("--rundir", default=None, help="default results/<dataset>/<method>_<tag>")
    ap.add_argument("--build-cache", action="store_true",
                    help="iSAID only: cache the retained text channels for --fold, then stop")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VAL")
    return ap.parse_args()


def report(areas_dir, header, fold=None):
    """Sum the shards -> per-class IoU and accuracy, plus the enrolled/retained split."""
    from src.fewshot.protocol import combined_areas, split_miou   # pulls in torch, so keep it local

    ai, au, al, _, classes = combined_areas(areas_dir)
    iou = np.where(au > 0, ai / np.maximum(au, 1e-9), np.nan)
    acc = np.where(al > 0, ai / np.maximum(al, 1e-9), np.nan)
    lines = [header, f"{'Class':24s} {'IoU':>7s} {'Acc':>7s}"]
    lines += [f"{str(c):24s} {i * 100:7.2f} {a * 100:7.2f}" for c, i, a in zip(classes, iou, acc)]
    lines += ["-" * 40,
              f"mIoU = {np.nanmean(iou) * 100:.2f}  |  mAcc = {np.nanmean(acc) * 100:.2f}"
              f"  |  aAcc = {ai.sum() / al.sum() * 100:.2f}"]
    if fold is not None:
        lines.append(split_miou(areas_dir, fold))
    return "\n".join(lines)


def build_cache(fold, gpus):
    out = os.path.join(launch.ROOT, SEEN_CACHE)
    n = len(D.list_val_patches(os.path.join(launch.ROOT, "datasets/isaid"), "val"))
    print(f"[evaluate] caching the text channels of set {fold} over {n} patches")
    jobs = [(gpus[i], ["-m", "src.fewshot.seen_cache", "--start", str(s), "--end", str(e),
                       "--shard", str(i), "--out", SEEN_CACHE, "--sets", str(fold)],
             os.path.join(out, "logs", f"shard_{i}.log"), f"patches [{s},{e})")
            for i, (s, e) in enumerate(launch.shard_ranges(n, len(gpus)))]
    launch.run_parallel(jobs, what="cache shard")
    print(report(os.path.join(out, "zero_shot_areas"), "=== zero-shot, full vocabulary ==="))
    print(f"[evaluate] cache -> {SEEN_CACHE}")


def main():
    args = parse_args()
    gpus = launch.parse_gpus(args.gpus)
    isaid = args.dataset == "isaid"
    fold = args.fold if isaid and str(args.fold).lower() not in ("none", "") else None

    if args.build_cache:
        if not isaid or fold is None:
            raise SystemExit("[evaluate] --build-cache is iSAID only and needs a --fold")
        return build_cache(fold, gpus)

    shots = 0 if args.method in NO_SUPPORT else args.shots
    if args.method in NO_SUPPORT and args.shots:
        print(f"[evaluate] {args.method} uses no support; ignoring --shots {args.shots}")
    parts = ([f"f{fold}"] if fold else []) + ([f"k{shots}", f"s{args.seed}"] if shots else [])
    tag = "_".join(parts) or "full vocabulary"
    rundir = args.rundir or os.path.join("results", args.dataset, "_".join([args.method] + parts))
    rundir = rundir if os.path.isabs(rundir) else os.path.join(launch.ROOT, rundir)
    config = args.config or f"configs/fewshot/{args.method}.yaml"

    token_arg = []
    if args.method == "ti":
        tokens = args.tokens or os.path.join(
            "results", args.dataset, "tokens",
            (f"f{fold}_" if fold else "") + f"k{shots}_s{args.seed}", "tokens.pt")
        tokens = tokens if os.path.isabs(tokens) else os.path.join(launch.ROOT, tokens)
        if not os.path.exists(tokens):
            raise SystemExit(f"[evaluate] no tokens at {tokens}; run train.py or pass --tokens")
        token_arg = ["--token-cache", tokens]

    if isaid:
        module = "src.fewshot.runner"
        axes = ["--fold", str(fold) if fold else "none"]
        n = len(D.list_val_patches(os.path.join(launch.ROOT, "datasets/isaid"), "val"))
    else:
        module = "src.fewshot.runner_generic"
        axes = ["--dataset", args.dataset]
        n = eval_patch_count(args.dataset)

    overrides = [x for kv in args.sets for x in ("--set", kv)]
    areas = os.path.join(rundir, "areas")
    os.makedirs(areas, exist_ok=True)
    print(f"[evaluate] {args.method} on {args.dataset} ({tag}), {n} patches over {len(gpus)} GPU(s)"
          f"\n           -> {os.path.relpath(rundir, launch.ROOT)}")
    # this run rewrites every shard, so clear leftovers from a run on more GPUs:
    # combined_areas would otherwise sum them into the total
    stale = glob.glob(os.path.join(areas, "shard_*.npz"))
    for p in stale:
        os.remove(p)
    if stale:
        print(f"           (removed {len(stale)} shard file(s) from a previous run)")

    jobs = [(gpus[i], ["-m", module, "--config", config, *axes,
                       "--shots", str(shots), "--seed", str(args.seed),
                       "--start", str(s), "--end", str(e), "--rundir", rundir,
                       "--out", os.path.join(areas, f"shard_{i}.npz"), *token_arg, *overrides],
             os.path.join(areas, f"shard_{i}.log"), f"patches [{s},{e})")
            for i, (s, e) in enumerate(launch.shard_ranges(n, len(gpus)))]
    launch.run_parallel(jobs, what="shard")

    text = report(areas, f"=== {args.dataset} / {args.method} / {tag} ===", fold if isaid else None)
    print(text)
    with open(os.path.join(rundir, "metrics.txt"), "w") as fh:
        fh.write(text + "\n")
    print(f"[evaluate] metrics -> {os.path.relpath(rundir, launch.ROOT)}/metrics.txt"
          f"  (resolved config in the same directory)")


if __name__ == "__main__":
    main()
