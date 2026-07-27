"""iSAID: class definitions, query enumeration and k-shot support sampling.

Sixteen classes, background plus fifteen foreground. Display names come from the mmseg
iSAIDDataset METAINFO and the prompt words from cls_iSAID.txt.
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .base import SupportExample

ISAID_CLASSES = (
    "background", "ship", "store_tank", "baseball_diamond", "tennis_court",
    "basketball_court", "Ground_Track_Field", "Bridge", "Large_Vehicle",
    "Small_Vehicle", "Helicopter", "Swimming_pool", "Roundabout",
    "Soccer_ball_field", "plane", "Harbor",
)
ISAID_PROMPTS = (
    "background", "ship", "store tank", "baseball diamond", "tennis court",
    "basketball court", "ground track field", "bridge", "large vehicle",
    "small vehicle", "helicopter", "swimming pool", "roundabout",
    "soccer ball field", "plane", "harbor",
)
NUM_CLS = len(ISAID_CLASSES)
BG_IDX = 0
IGNORE_INDEX = 255

# Enrollment sets: classes whose zero-shot per-class IoU falls below the threshold get a
# learned token, the rest stay on their names. Nested, w10 subset of w15 subset of w20.
ISAID_WEAK_SETS = {
    "w10": [2, 3, 5, 6, 13],                  # IoU < 10
    "w15": [2, 3, 5, 6, 10, 13],              # + helicopter
    "w20": [2, 3, 5, 6, 7, 10, 12, 13, 15],   # + bridge, roundabout, harbor
}
SEG_MAP_SUFFIX = "_instance_color_RGB.png"


def fold_split(fold):
    """Enrollment set name -> (classes left on their names, classes given a token)."""
    if fold is None:
        return set(), set()
    unseen = set(ISAID_WEAK_SETS[str(fold)])
    seen = set(range(1, NUM_CLS)) - unseen
    return seen, unseen


@dataclass
class QueryItem:
    patch_id: str
    img_path: str
    gt_path: str


def load_gt(gt_path):
    """Label map [H,W] uint8, 0..15 with 255 = ignore. ann_dir holds mode-L index PNGs."""
    return np.array(Image.open(gt_path))


def list_val_patches(data_root, split="val"):
    img_dir = os.path.join(data_root, "img_dir", split)
    ann_dir = os.path.join(data_root, "ann_dir", split)
    items = []
    for p in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
        pid = os.path.splitext(os.path.basename(p))[0]
        items.append(QueryItem(pid, p, os.path.join(ann_dir, pid + SEG_MAP_SUFFIX)))
    return items


def _class_index(data_root, split, min_px=50, cache_name=None):
    """Patch ids in which each class covers at least min_px pixels. Cached as JSON."""
    cache = os.path.join(data_root, cache_name or f"_{split}_class_index.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return {int(k): v for k, v in json.load(f).items()}
    idx = {c: [] for c in range(NUM_CLS)}
    for it in list_val_patches(data_root, split):
        if not os.path.exists(it.gt_path):
            continue
        gt = load_gt(it.gt_path)
        vals, counts = np.unique(gt, return_counts=True)
        for v, n in zip(vals, counts):
            if v < NUM_CLS and n >= min_px:
                idx[int(v)].append(it.patch_id)
    with open(cache, "w") as f:
        json.dump({str(k): v for k, v in idx.items()}, f)
    return idx


_PATCH_PX = 896 * 896        # iSAID patch size


def _class_areas(data_root, split, min_px=50, cache_name=None):
    """Per class, {patch_id: pixel count}. Cached as JSON, used by the min_rel filter."""
    cache = os.path.join(data_root, cache_name or f"_{split}_class_areas.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return {int(k): v for k, v in json.load(f).items()}
    areas = {c: {} for c in range(NUM_CLS)}
    for it in list_val_patches(data_root, split):
        if not os.path.exists(it.gt_path):
            continue
        gt = load_gt(it.gt_path)
        vals, counts = np.unique(gt, return_counts=True)
        for v, n in zip(vals, counts):
            if v < NUM_CLS and n >= min_px:
                areas[int(v)][it.patch_id] = int(n)
    with open(cache, "w") as f:
        json.dump({str(k): v for k, v in areas.items()}, f)
    return areas


def _make_support(data_root, split, patch_id, class_idx):
    img = Image.open(os.path.join(data_root, "img_dir", split, patch_id + ".png")).convert("RGB")
    gt_path = os.path.join(data_root, "ann_dir", split, patch_id + SEG_MAP_SUFFIX)
    gt = load_gt(gt_path)
    mask = (gt == class_idx).astype(np.uint8)
    return SupportExample(image=img, mask=mask, class_name=ISAID_CLASSES[class_idx],
                          patch_id=patch_id, gt_path=gt_path)


def sample_support(data_root, unseen_ids, shots, seed, support_source="train", min_px=50,
                   fixed=None, min_rel=0.0):
    """Draw k (image, binary mask) support pairs per enrolled class.

    With support_source="val_holdout" the drawn patch ids are returned as well, so the
    caller can remove them from the evaluation split. min_rel is the minimum fraction of
    the patch the class must cover: below roughly one percent the signal disappears at
    the fitting resolution and the fit collapses.

    Returns ({class: [SupportExample]}, holdout ids).
    """
    rng = random.Random(seed)
    split = "train" if support_source == "train" else "val"
    cache = "_train_class_index.json" if support_source == "train" else "_val_class_index.json"
    idx = _class_index(data_root, split, min_px=min_px, cache_name=cache)
    areas = _class_areas(data_root, split, min_px=min_px) if min_rel > 0 else None
    support_by_class, holdout = {}, set()
    for c in sorted(unseen_ids):
        cands = list(idx.get(c, []))
        if areas is not None:
            big = [p for p in cands if areas.get(c, {}).get(p, 0) >= min_rel * _PATCH_PX]
            if len(big) >= shots:
                cands = big
            else:                                # too few pass, take the largest instead
                cands = sorted(cands, key=lambda p: areas.get(c, {}).get(p, 0), reverse=True)[
                    :max(shots * 4, len(big))]
                print(f"[data] {ISAID_CLASSES[c]}: only {len(big)} candidates pass min_rel, "
                      f"falling back to the {len(cands)} largest")
        if len(cands) < shots:
            raise RuntimeError(f"{ISAID_CLASSES[c]}: {len(cands)} support candidates < {shots} shots "
                               f"(source={support_source}); run scripts/prepare_isaid.py")
        picks = rng.sample(cands, shots)   # drawn even when fixed, to keep the rng stream
        if fixed and ISAID_CLASSES[c] in fixed:
            picks = list(fixed[ISAID_CLASSES[c]])[:shots]
        support_by_class[ISAID_CLASSES[c]] = [_make_support(data_root, split, pid, c) for pid in picks]
        if support_source == "val_holdout":
            holdout.update(picks)
    return support_by_class, holdout


def load_isaid(data_root, fold=None, shots=0, seed=0, support_source="train",
               need_support=False, min_px=50, support_list=None, min_rel=0.0):
    """Class metadata, query items and the sampled support for iSAID."""
    seen_ids, unseen_ids = fold_split(fold)
    query_items = list_val_patches(data_root, "val")
    support_by_class, holdout = {}, set()
    if need_support and unseen_ids and shots > 0:
        fixed = None
        if support_list:
            with open(support_list) as f:
                fixed = json.load(f)
            print(f"[data] support pinned for {sorted(fixed)} from {support_list}")
        support_by_class, holdout = sample_support(
            data_root, unseen_ids, shots, seed, support_source, min_px, fixed=fixed,
            min_rel=min_rel)
        if holdout:
            query_items = [q for q in query_items if q.patch_id not in holdout]
    return dict(
        class_names=list(ISAID_CLASSES),
        class_prompts=list(ISAID_PROMPTS),
        seen_ids=seen_ids,
        unseen_ids=unseen_ids,
        support_by_class=support_by_class,
        query_items=query_items,
    )
