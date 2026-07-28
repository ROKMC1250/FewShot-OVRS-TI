"""One iSAID evaluation shard, launched per GPU by evaluate.py.

  python -m fewshot_ti.runner --config configs/fewshot/ti.yaml \
      --fold w10 --shots 5 --seed 0 --start 0 --end 2911 --rundir results/isaid/...

Model and evaluation settings come from the yaml; the arguments carry only the
experiment axes, the shard range and the output paths.
"""
from __future__ import annotations

import argparse
import os

import torch
from PIL import Image

from . import data
from .config import get, load_config, save_config
from .methods import build_method
from .protocol import (AreaAccumulator, SegEarthScorer, argmax_with_thd,
                       assemble_pred_batch_cached, assemble_volume_batch, seen_cache_ok)
from .viz import save_preds_batch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", default="none", help="w10 | w15 | w20 | none")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--rundir", default=None)
    ap.add_argument("--out", default=None, help="shard NPZ (default rundir/areas/shard_0.npz)")
    ap.add_argument("--train-only", action="store_true", help="fit and cache tokens, then stop")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VAL")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.sets)
    method_name = cfg["method"]
    f_arg = str(args.fold).strip().lower()
    fold = None if f_arg in ("none", "-1", "") else f_arg
    device = get(cfg, "runtime.device", "cuda")

    method = build_method(method_name, cfg)
    uses_support = (method_name != "zero_shot") and (fold is not None) and args.shots > 0

    ds = data.load_isaid(
        get(cfg, "dataset.data_root", "datasets/isaid"), fold=fold, shots=args.shots,
        seed=args.seed, support_source=get(cfg, "support.source", "val_holdout"),
        need_support=uses_support, min_px=get(cfg, "support.min_px", 50),
        support_list=get(cfg, "support.list", None),
        min_rel=get(cfg, "support.min_rel", 0.0),
    )
    class_names, class_prompts = ds["class_names"], ds["class_prompts"]
    seen_ids, unseen_ids = ds["seen_ids"], ds["unseen_ids"]
    qitems = ds["query_items"]
    end = len(qitems) if args.end < 0 else args.end
    qitems = qitems[args.start:end]

    out = args.out or (os.path.join(args.rundir, "areas", "shard_0.npz") if args.rundir
                       else "areas_shard.npz")
    pred_dir = os.path.join(args.rundir, "preds") if args.rundir else None
    if args.rundir:
        save_config(cfg, args.rundir, extra=dict(
            method=method_name, fold=args.fold, shots=args.shots, seed=args.seed))
    if not args.train_only and os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    scorer = SegEarthScorer(
        confidence_threshold=get(cfg, "eval.conf_thd", 0.4), device=device,
        use_sem_seg=get(cfg, "eval.use_sem_seg", True),
        use_presence_score=get(cfg, "eval.use_presence_score", True),
        use_transformer_decoder=get(cfg, "eval.use_transformer_decoder", True),
        checkpoint_path=get(cfg, "eval.sam3_checkpoint", None),
    ).build()
    method.build(scorer=scorer, device=device)
    if hasattr(method, "token_cache"):
        method.token_cache = args.token_cache
    if method.requires_training:
        method.train(ds["support_by_class"], [class_names[c] for c in sorted(unseen_ids)])
    if args.train_only:
        print("[runner] --train-only: tokens cached, skipping evaluation", flush=True)
        return
    for c in sorted(unseen_ids):
        method.setup_class(ds["support_by_class"].get(class_names[c], []), class_names[c])

    acc = AreaAccumulator(num_cls=data.NUM_CLS, ignore_index=data.IGNORE_INDEX)
    qb = max(1, get(cfg, "eval.query_batch", 4))
    gchunk = max(16, get(cfg, "eval.ground_chunk", 64))
    prob_thd = get(cfg, "eval.prob_thd", 0.5)
    cache_dir = get(cfg, "eval.seen_cache", None)
    use_cache = (method_name != "zero_shot" and unseen_ids and
                 seen_cache_ok(cache_dir, fold, class_prompts, get(cfg, "eval.conf_thd", 0.4)))
    print(f"[runner] method={method_name} fold={fold} shots={args.shots} seed={args.seed} "
          f"seen_cache={'on' if use_cache else 'off'} enrolled={sorted(unseen_ids)} "
          f"patches={len(qitems)} -> {out}", flush=True)

    done = 0
    for s in range(0, len(qitems), qb):
        batch = qitems[s:s + qb]
        images = [Image.open(q.img_path).convert("RGB") for q in batch]
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if use_cache:
                preds, _, _, _ = assemble_pred_batch_cached(
                    images, batch, scorer, method, class_prompts, unseen_ids,
                    cache_dir, fold, prob_thd=prob_thd, bg_idx=data.BG_IDX, ground_chunk=gchunk)
            else:
                vols = assemble_volume_batch(images, scorer, method, class_prompts,
                                             seen_ids, unseen_ids, ground_chunk=gchunk)
                preds = [argmax_with_thd(v, prob_thd=prob_thd, bg_idx=data.BG_IDX) for v in vols]
        save_preds_batch(batch, preds, pred_dir=pred_dir)
        for q, pred in zip(batch, preds):
            acc.update(pred, data.load_gt(q.gt_path))
        done += len(batch)
        if done // 500 != (done - len(batch)) // 500:
            print(f"  {done}/{len(qitems)}", flush=True)

    acc.save_npz(out, class_names)
    print(f"[runner] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
