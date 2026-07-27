"""The seven datasets other than iSAID.

Per-dataset metadata is taken from SegEarth-OV3: display names from the METAINFO,
prompts from the comma-separated groups in cls_<ds>.txt, and reduce_zero / prob_thd /
conf_thd / paths from configs/cfg_<ds>.py. Every foreground class is enrolled; index 0
stays on its name and acts as the background channel behind prob_thd.
"""
from __future__ import annotations

import glob
import json
import os
import random

import numpy as np
from PIL import Image

from .base import SupportExample

IGNORE_INDEX = 255
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(_ROOT, p)


# display = METAINFO class names; prompts = comma-separated synonym groups from cls_<ds>.txt
REGISTRY = {
    "loveda": dict(
        data_root="datasets/loveda", reduce_zero=True, prob_thd=0.5, conf_thd=0.5,
        display=["background", "building", "road", "water", "barren", "forest", "agricultural"],
        prompts=[["background"], ["building", "house"], ["road"], ["water"],
                 ["barren", "bareland", "soil"], ["forest", "tree"], ["agricultural"]],
        eval=dict(img="img_dir/val", ann="ann_dir/val", img_suf=".png", ann_suf=".png"),
        train=dict(img="img_dir/train", ann="ann_dir/train", img_suf=".png", ann_suf=".png"),
    ),
    "openearthmap": dict(
        data_root="datasets/openearthmap", reduce_zero=False, prob_thd=0.1, conf_thd=0.1,
        display=["background", "bareland", "grass", "pavement", "road", "tree", "water",
                 "cropland", "building"],
        prompts=[["background"], ["bareland", "barren"], ["grass"], ["pavement"], ["road"],
                 ["tree", "forest"], ["water", "river"], ["cropland"], ["building", "roof", "house"]],
        eval=dict(img="val/images", ann="val/labels", img_suf=".tif", ann_suf=".tif"),
        train=dict(img="train/images", ann="train/labels", img_suf=".tif", ann_suf=".tif"),
    ),
    "potsdam": dict(
        data_root="datasets/potsdam", reduce_zero=True, prob_thd=0.1, conf_thd=0.2,
        display=["impervious_surface", "building", "low_vegetation", "tree", "car", "clutter"],
        prompts=[["road"], ["building"], ["grass"], ["tree"], ["car"], ["clutter"]],
        eval=dict(img="img_dir/val", ann="ann_dir/val", img_suf=".png", ann_suf=".png"),
        train=dict(img="img_dir/train", ann="ann_dir/train", img_suf=".png", ann_suf=".png"),
    ),
    "vaihingen": dict(
        data_root="datasets/vaihingen", reduce_zero=True, prob_thd=0.1, conf_thd=0.4,
        display=["impervious_surface", "building", "low_vegetation", "tree", "car", "clutter"],
        prompts=[["road"], ["building"], ["grass"], ["tree"], ["car"], ["clutter"]],
        eval=dict(img="img_dir/val", ann="ann_dir/val", img_suf=".png", ann_suf=".png"),
        train=dict(img="img_dir/train", ann="ann_dir/train", img_suf=".png", ann_suf=".png"),
    ),
    "udd5": dict(
        data_root="datasets/udd5", reduce_zero=False, prob_thd=0.1, conf_thd=0.5,
        display=["vegetation", "building", "road", "vehicle", "other"],
        prompts=[["vegetation"], ["building"], ["road"], ["vehicle"], ["background"]],
        eval=dict(img="val/src", ann="val/gt", img_suf=".JPG", ann_suf=".png"),
        train=dict(img="train/src", ann="train/gt", img_suf=".JPG", ann_suf=".png"),
    ),
    "vdd": dict(
        data_root="datasets/vdd", reduce_zero=False, prob_thd=0.3, conf_thd=0.5,
        display=["other", "wall", "road", "vegetation", "vehicle", "roof", "water"],
        prompts=[["background"], ["facade"], ["road"], ["vegetation"], ["vehicle"], ["roof"], ["water"]],
        eval=dict(img="test/src", ann="test/gt", img_suf=".JPG", ann_suf=".png"),
        train=dict(img="train/src", ann="train/gt", img_suf=".JPG", ann_suf=".png"),
    ),
    "uavid": dict(  # official test labels are not released; eval and support share a local pool
        data_root="datasets/uavid", reduce_zero=False, prob_thd=0.3, conf_thd=0.3,
        display=["background", "building", "road", "car", "tree", "vegetation", "human"],
        prompts=[["background"], ["building"], ["road"], ["car"], ["tree"], ["vegetation"], ["human"]],
        eval=dict(img="img_dir/test", ann="ann_dir/test", img_suf=".png", ann_suf=".png"),
        train=dict(img="img_dir/test", ann="ann_dir/test", img_suf=".png", ann_suf=".png"),
    ),
}


def make_gt_loader(reduce_zero):
    """Raw label map -> the same index map mmseg produces (reduce_zero_label)."""
    def _load(path):
        g = np.array(Image.open(path))
        if g.ndim == 3:
            g = g[..., 0]
        if reduce_zero:
            g = g.astype(np.int32)
            g[g == 0] = 255
            g = g - 1
            g[g == 254] = 255           # what was 255 before the shift stays ignore
            g = g.astype(np.uint8)
        return g
    return _load


class _Q:
    __slots__ = ("patch_id", "img_path", "gt_path")

    def __init__(self, pid, img, gt):
        self.patch_id, self.img_path, self.gt_path = pid, img, gt


def _list_patches(root, spec):
    img_d = _abs(os.path.join(root, spec["img"]))
    ann_d = _abs(os.path.join(root, spec["ann"]))
    items = []
    for p in sorted(glob.glob(os.path.join(img_d, "*" + spec["img_suf"]))):
        pid = os.path.basename(p)[: -len(spec["img_suf"])]
        gt = os.path.join(ann_d, pid + spec["ann_suf"])
        if os.path.exists(gt):
            items.append(_Q(pid, p, gt))
    return items


def eval_patch_count(name):
    """Patches in the evaluation split, before the support hold-out. Used to plan shards."""
    R = REGISTRY[name]
    return len(_list_patches(R["data_root"], R["eval"]))


def _class_areas(items, num_cls, gt_loader, cache_path, min_px=50):
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return {int(k): v for k, v in json.load(f).items()}
    areas = {c: {} for c in range(num_cls)}
    for it in items:
        gt = gt_loader(it.gt_path)
        vals, counts = np.unique(gt, return_counts=True)
        for v, n in zip(vals, counts):
            if v < num_cls and n >= min_px:
                areas[int(v)][it.patch_id] = int(n)
    with open(cache_path, "w") as f:
        json.dump({str(k): v for k, v in areas.items()}, f)
    return areas


def load_dataset(name, shots=0, seed=0, need_support=False, min_px=50, min_rel=0.0):
    """Class metadata, query items and the sampled support for one dataset."""
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset '{name}'. options: {sorted(REGISTRY)} (iSAID: data.load_isaid)")
    R = REGISTRY[name]
    root, num_cls = R["data_root"], len(R["display"])
    gt_loader = make_gt_loader(R["reduce_zero"])
    query_items = _list_patches(root, R["eval"])

    unseen_ids = set(range(1, num_cls))          # index 0 is the background channel
    seen_ids = set()

    support_by_class, holdout = {}, set()
    if need_support and shots > 0 and unseen_ids:
        sup_items = _list_patches(root, R["train"])
        cache = _abs(os.path.join(root, f"_train_areas_{num_cls}c.json"))
        areas = _class_areas(sup_items, num_cls, gt_loader, cache, min_px=min_px)
        by_pid = {it.patch_id: it for it in sup_items}
        rng = random.Random(seed)
        same_pool = R["train"]["img"] == R["eval"]["img"]    # uavid draws from the eval pool
        for c in sorted(unseen_ids):
            pool = areas.get(c, {})
            cands = list(pool.keys())
            if min_rel > 0:
                big = [p for p in cands
                       if pool[p] >= min_rel * _img_px(by_pid[p].img_path)]
                cands = big if len(big) >= shots else sorted(
                    cands, key=lambda p: pool[p], reverse=True)[:max(shots * 4, len(big))]
            if len(cands) < shots:
                if not cands:
                    print(f"[gen-data] {name}/{R['display'][c]}: no support candidate, "
                          f"left on its name", flush=True)
                    seen_ids.add(c)
                    continue
                picks = cands                       # fewer candidates than shots
            else:
                picks = rng.sample(cands, shots)
            exs = []
            for pid in picks:
                it = by_pid[pid]
                gt = gt_loader(it.gt_path)
                exs.append(SupportExample(
                    image=Image.open(it.img_path).convert("RGB"),
                    mask=(gt == c).astype(np.uint8), class_name=R["display"][c],
                    patch_id=pid, gt_path=it.gt_path))
            support_by_class[R["display"][c]] = exs
            if same_pool:
                holdout.update(picks)
        unseen_ids = set(c for c in unseen_ids if R["display"][c] in support_by_class)
        if holdout:
            query_items = [q for q in query_items if q.patch_id not in holdout]

    return dict(
        class_names=list(R["display"]),
        class_prompts=[list(p) for p in R["prompts"]],
        seen_ids=seen_ids, unseen_ids=unseen_ids,
        support_by_class=support_by_class, query_items=query_items,
        num_cls=num_cls, bg_idx=0, ignore_index=IGNORE_INDEX,
        prob_thd=R["prob_thd"], conf_thd=R["conf_thd"], gt_loader=gt_loader,
        reduce_zero=R["reduce_zero"],
    )


def _img_px(path):
    with Image.open(path) as im:
        return im.size[0] * im.size[1]
