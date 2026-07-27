"""Prediction output.

Index maps are written as mode-L PNGs whose pixel values are the class index, so they
look black in a viewer but read back exactly. Mode-P is avoided: on Pillow 12 the
palette round trip no longer preserves the indices.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image


def _to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def save_pred_png(pred, pred_dir, patch_id):
    os.makedirs(pred_dir, exist_ok=True)
    Image.fromarray(_to_np(pred).astype(np.uint8)).save(os.path.join(pred_dir, patch_id + ".png"))


def save_preds_batch(items, preds, pred_dir=None):
    if pred_dir is None:
        return
    preds = _to_np(preds) if hasattr(preds, "detach") else preds
    for q, p in zip(items, preds):
        save_pred_png(p, pred_dir, q.patch_id)
