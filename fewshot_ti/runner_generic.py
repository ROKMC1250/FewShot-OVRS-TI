"""One evaluation shard for the seven datasets other than iSAID.

Same substrate, methods and metric as runner.py; the class metadata (count, background
index, ignore index, thresholds, display names, prompts) comes from datasets.py.

  python -m fewshot_ti.runner_generic --config configs/fewshot/ti.yaml \
      --dataset vdd --shots 5 --seed 0 --rundir results/vdd/ti_k5_s0
"""
from __future__ import annotations

import argparse
import os

import torch
from PIL import Image

from . import datasets as gd
from .config import get, load_config, save_config
from .methods import build_method
from .protocol import AreaAccumulator, SegEarthScorer, argmax_with_thd
from .viz import save_preds_batch


def _text_spec(prompt_list):
    """A synonym group becomes a multi-spec, fused by a channel max."""
    if isinstance(prompt_list, (list, tuple)):
        if len(prompt_list) > 1:
            return {"multi": [{"text": n} for n in prompt_list]}
        return {"text": prompt_list[0]}
    return {"text": prompt_list}


def _primary(prompt_list):
    return prompt_list[0] if isinstance(prompt_list, (list, tuple)) else prompt_list


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True,
                    help="loveda | openearthmap | potsdam | vaihingen | udd5 | vdd | uavid")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--rundir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VAL")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.sets)
    method_name = cfg["method"]
    device = get(cfg, "runtime.device", "cuda")
    method = build_method(method_name, cfg)
    uses_support = (method_name != "zero_shot") and args.shots > 0

    ds = gd.load_dataset(
        args.dataset, shots=args.shots, seed=args.seed, need_support=uses_support,
        min_px=get(cfg, "support.min_px", 50), min_rel=get(cfg, "support.min_rel", 0.0))
    class_names, class_prompts = ds["class_names"], ds["class_prompts"]
    unseen_ids = ds["unseen_ids"]
    num_cls, bg_idx, ignore = ds["num_cls"], ds["bg_idx"], ds["ignore_index"]
    prob_thd = ds["prob_thd"]
    qitems = ds["query_items"]
    end = len(qitems) if args.end < 0 else args.end
    qitems = qitems[args.start:end]

    out = args.out or (os.path.join(args.rundir, "areas", "shard_0.npz") if args.rundir
                       else "areas_shard.npz")
    pred_dir = os.path.join(args.rundir, "preds") if args.rundir else None
    if args.rundir:
        save_config(cfg, args.rundir, extra=dict(
            method=method_name, dataset=args.dataset, shots=args.shots, seed=args.seed,
            enrolled=sorted(unseen_ids), num_cls=num_cls,
            prob_thd=prob_thd, conf_thd=ds["conf_thd"]))
    if not args.train_only and os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    scorer = SegEarthScorer(
        confidence_threshold=ds["conf_thd"], device=device,
        use_sem_seg=get(cfg, "eval.use_sem_seg", True),
        use_presence_score=get(cfg, "eval.use_presence_score", True),
        use_transformer_decoder=get(cfg, "eval.use_transformer_decoder", True),
        checkpoint_path=get(cfg, "eval.sam3_checkpoint", None),
    ).build()
    method.build(scorer=scorer, device=device)

    # the trainer needs dataset-aware class indices and label loading, not the iSAID constants
    method.cls_meta = {class_names[c]: (c, _primary(class_prompts[c])) for c in range(num_cls)}
    method.gt_loader = ds["gt_loader"]

    if hasattr(method, "token_cache"):
        method.token_cache = args.token_cache
    if method.requires_training:
        method.train(ds["support_by_class"], [class_names[c] for c in sorted(unseen_ids)])
    if args.train_only:
        print("[runner_generic] --train-only: tokens cached, skipping evaluation", flush=True)
        return
    for c in sorted(unseen_ids):
        method.setup_class(ds["support_by_class"].get(class_names[c], []), class_names[c])

    acc = AreaAccumulator(num_cls=num_cls, ignore_index=ignore)
    gchunk = max(16, get(cfg, "eval.ground_chunk", 64))
    print(f"[runner_generic] {args.dataset} method={method_name} shots={args.shots} "
          f"num_cls={num_cls} prob_thd={prob_thd} conf={ds['conf_thd']} "
          f"enrolled={sorted(unseen_ids)} patches={len(qitems)} -> {out}", flush=True)

    done = 0
    for q in qitems:                             # one at a time: image sizes vary within a dataset
        image = Image.open(q.img_path).convert("RGB")
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            scorer.set_image_batch([image])
            specs = [method.unseen_spec(class_names[c], _primary(class_prompts[c]), c)
                     if c in unseen_ids else _text_spec(class_prompts[c]) for c in range(num_cls)]
            vols = scorer.score_volume_multi(specs, ground_chunk=gchunk)
            pred = argmax_with_thd(vols[0], prob_thd=prob_thd, bg_idx=bg_idx)
        save_preds_batch([q], [pred], pred_dir=pred_dir)
        acc.update(pred, ds["gt_loader"](q.gt_path))
        done += 1
        if done % 200 == 0:
            print(f"  {done}/{len(qitems)}", flush=True)

    acc.save_npz(out, class_names)
    print(f"[runner_generic] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
