"""Cache the text channels of the classes left on their names.

Those channels are the same in every run, so storing their per-pixel max and argmax is
exactly equivalent to keeping all sixteen channels: the enrolled classes compete against
the max, and the id map resolves the winner when a retained class wins.

The same pass is a full zero-shot evaluation, so it also writes an areas NPZ.

  python evaluate.py --dataset isaid --fold w10 --build-cache --gpus 0,1,2,3
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from . import data as D
from .protocol import AreaAccumulator, SegEarthScorer, argmax_with_thd

CACHE_ROOT = "results/isaid/_seen_cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--out", default=CACHE_ROOT)
    ap.add_argument("--data-root", default="datasets/isaid")
    ap.add_argument("--conf-thd", type=float, default=0.4)
    ap.add_argument("--checkpoint", default=None, help="local sam3.pt; default is the HF cache")
    ap.add_argument("--prob-thd", type=float, default=0.5)
    ap.add_argument("--query-batch", type=int, default=4)
    ap.add_argument("--ground-chunk", type=int, default=32)
    ap.add_argument("--sets", default="w10",
                    help="comma-separated enrollment sets; existing entries are kept")
    args = ap.parse_args()

    from PIL import Image
    keys = [k.strip() for k in args.sets.split(",") if k.strip()]
    keys = [int(k) if k.lstrip("-").isdigit() else k for k in keys]
    folds = {f: sorted({0} | D.fold_split(f)[0]) for f in keys}   # retained classes plus background
    for f in folds:
        os.makedirs(os.path.join(args.out, f"fold{f}"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "zero_shot_areas"), exist_ok=True)
    if args.shard == 0:
        meta_p = os.path.join(args.out, "meta.json")
        meta = dict(prompts=list(D.ISAID_PROMPTS), conf_thd=args.conf_thd, folds={})
        if os.path.exists(meta_p):        # keep entries for other sets when the meta agrees
            with open(meta_p) as fp:
                old = json.load(fp)
            if old.get("prompts") == meta["prompts"] and abs(old.get("conf_thd", -1) - args.conf_thd) < 1e-6:
                meta["folds"] = old.get("folds", {})
        meta["folds"].update({str(f): ids for f, ids in folds.items()})
        with open(meta_p, "w") as fp:
            json.dump(meta, fp)

    qitems = D.list_val_patches(args.data_root, "val")
    end = len(qitems) if args.end < 0 else args.end
    qitems = qitems[args.start:end]
    specs = [{"text": w} for w in D.ISAID_PROMPTS]

    scorer = SegEarthScorer(confidence_threshold=args.conf_thd, device="cuda",
                            checkpoint_path=args.checkpoint).build()
    acc = AreaAccumulator(num_cls=D.NUM_CLS, ignore_index=D.IGNORE_INDEX)
    fold_ids = {f: torch.tensor(ids, device="cuda") for f, ids in folds.items()}

    print(f"[seen_cache] shard{args.shard} [{args.start},{end}) → {args.out}", flush=True)
    qb = args.query_batch
    for s in range(0, len(qitems), qb):
        batch = qitems[s:s + qb]
        images = [Image.open(q.img_path).convert("RGB") for q in batch]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            scorer.set_image_batch(images)
            vols = scorer.score_volume_multi(specs, ground_chunk=args.ground_chunk)  # [B,16,h,w]
        for i, q in enumerate(batch):
            vol = vols[i]
            # areas for the zero-shot check
            acc.update(argmax_with_thd(vol, prob_thd=args.prob_thd, bg_idx=D.BG_IDX),
                       D.load_gt(q.gt_path))
            # per set: (max, argmax id)
            for f, ids in fold_ids.items():
                sub = vol[ids]
                m, a = sub.max(0)
                sidx = ids[a]                               # map back to real class indices
                np.savez(os.path.join(args.out, f"fold{f}", q.patch_id + ".npz"),
                         m=m.half().cpu().numpy(), i=sidx.to(torch.uint8).cpu().numpy())
        if (s + qb) % 500 < qb:
            print(f"  {min(s + qb, len(qitems))}/{len(qitems)}", flush=True)

    acc.save_npz(os.path.join(args.out, "zero_shot_areas", f"shard_{args.shard}.npz"),
                 list(D.ISAID_CLASSES))
    print(f"[seen_cache] shard{args.shard} done", flush=True)


if __name__ == "__main__":
    main()
