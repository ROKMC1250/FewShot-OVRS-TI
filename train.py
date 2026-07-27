#!/usr/bin/env python
"""Fit the pseudo-word tokens for one dataset and write them to a token file.

  python train.py --dataset isaid --fold w10 --shots 5 --seed 0 --gpus 0
  python train.py --dataset potsdam --shots 5 --seed 0 --gpus 0

Passing more than one learning rate fits one candidate per rate, one GPU each, and keeps
per class the candidate with the best fit on its own support. That is the recipe behind
the reported iSAID numbers:

  python train.py --dataset isaid --fold w10 --shots 5 --seed 0 --lr 1e-2 3e-2 --gpus 0,1
"""
from __future__ import annotations

import argparse
import os

import torch

from src.fewshot import launch
from src.fewshot.datasets_generic import REGISTRY


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="isaid", choices=["isaid", *sorted(REGISTRY)])
    ap.add_argument("--fold", default="w10", help="iSAID enrollment set: w10 | w15 | w20")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", nargs="+", default=["1e-2"])
    ap.add_argument("--gpus", default="0", help='e.g. "0,1,2"')
    ap.add_argument("--config", default="configs/fewshot/ti.yaml")
    ap.add_argument("--out", default=None,
                    help="token file (default results/<dataset>/tokens/<tag>/tokens.pt)")
    ap.add_argument("--tie-eps", type=float, default=1e-3,
                    help="fit difference below which the earlier learning rate wins")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VAL")
    return ap.parse_args()


def merge_by_fit(candidates, out_path, tie_eps):
    blobs = [torch.load(p, map_location="cpu") for p in candidates]
    merged = {}
    for cname in sorted(set().union(*[set(b) for b in blobs])):
        present = [(i, b[cname]) for i, b in enumerate(blobs) if cname in b]
        fits = [float(v[2]) if len(v) > 2 else -1.0 for _, v in present]
        best = max(range(len(present)), key=lambda j: (fits[j], -j))
        for j in range(best):
            if fits[best] - fits[j] <= tie_eps:
                best = j
                break
        merged[cname] = present[best][1]
        print(f"  {cname:<22} fit={fits[best]:.3f}  "
              f"from {os.path.basename(candidates[present[best][0]])}")
    torch.save(merged, out_path)


def main():
    args = parse_args()
    gpus = launch.parse_gpus(args.gpus)
    tag = (f"f{args.fold}_" if args.dataset == "isaid" else "") + f"k{args.shots}_s{args.seed}"
    out = args.out or os.path.join("results", args.dataset, "tokens", tag, "tokens.pt")
    out = out if os.path.isabs(out) else os.path.join(launch.ROOT, out)
    work = os.path.dirname(out)
    os.makedirs(work, exist_ok=True)

    axes = (["--fold", str(args.fold)] if args.dataset == "isaid"
            else ["--dataset", args.dataset])
    module = "src.fewshot.runner" if args.dataset == "isaid" else "src.fewshot.runner_generic"
    overrides = [x for kv in args.sets for x in ("--set", kv)]

    print(f"[train] {args.dataset} {tag}: {len(args.lr)} candidate(s) at lr {', '.join(args.lr)}")
    jobs, candidates = [], []
    for i, lr in enumerate(args.lr):
        cand = out if len(args.lr) == 1 else os.path.join(work, f"tokens_lr{lr}.pt")
        candidates.append(cand)
        if os.path.exists(cand):
            print(f"  [skip] lr={lr} already fitted -> {os.path.relpath(cand, launch.ROOT)}")
            continue
        argv = ["-m", module, "--config", args.config, *axes,
                "--shots", str(args.shots), "--seed", str(args.seed),
                "--rundir", work, "--token-cache", cand, "--train-only",
                "--set", f"train.lr={lr}", *overrides]
        jobs.append((gpus[i % len(gpus)], argv, os.path.join(work, f"train_lr{lr}.log"), f"lr={lr}"))
    if jobs:
        launch.run_parallel(jobs, what="fit")

    if len(candidates) > 1:
        print("[train] selecting per class by support fit")
        merge_by_fit(candidates, out, args.tie_eps)
    print(f"[train] tokens -> {os.path.relpath(out, launch.ROOT)}")


if __name__ == "__main__":
    main()
