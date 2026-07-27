"""Shared evaluation substrate.

- SegEarthScorer wraps the SegEarth-OV3 SAM3 fork: encode an image once, then score
  many classes against it, either from a text prompt or from a learned token.
- The three-stage OVSS post-processing (instance aggregation, dual-head fusion,
  presence filtering) follows SegEarth-OV3 and is mirrored in the training loss.
- AreaAccumulator uses mmseg's IoUMetric so the shard NPZ format matches the metric.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.harness.sam3_harness import Sam3Harness  # noqa: E402
from . import data as _data  # noqa: E402


class SegEarthScorer:
    """One image encode, many class scores, on the SegEarth-OV3 SAM3 fork."""

    def __init__(self, confidence_threshold=0.4, device="cuda",
                 use_sem_seg=True, use_presence_score=True, use_transformer_decoder=True,
                 segearth_ov3_root="repos/SegEarth-OV-3"):
        self.harness = Sam3Harness(
            segearth_ov3_root=segearth_ov3_root,
            confidence_threshold=confidence_threshold,
            device=device,
            use_sem_seg=use_sem_seg,
            use_presence_score=use_presence_score,
            use_transformer_decoder=use_transformer_decoder,
        )
        self.device = device
        self.state = None
        self._hw = None

    def build(self):
        self.harness.build()
        return self

    def set_image_batch(self, images):
        sizes = {im.size for im in images}
        assert len(sizes) == 1, f"images in a batch must share a size, got {sizes}"
        self.state = self.harness.processor.set_image_batch(list(images))
        self.batch = len(images)
        self._hw = (images[0].size[1], images[0].size[0])
        self._active = 0
        self._single_cache = {}

    def select(self, i):
        """Which image the per-image path (score_prompt) uses."""
        self._active = i

    def _single_state(self, i):
        if i in self._single_cache:
            return self._single_cache[i]
        bo = self.state["backbone_out"]

        def _slice(v):
            if torch.is_tensor(v):
                return v[i:i + 1]
            if isinstance(v, list):
                return [_slice(x) for x in v]
            if isinstance(v, dict):
                return {k: _slice(x) for k, x in v.items()}
            return v
        st = {
            "backbone_out": {k: _slice(v) for k, v in bo.items()},
            "original_height": self.state["original_heights"][i],
            "original_width": self.state["original_widths"][i],
        }
        self._single_cache[i] = st
        return st

    def score_prompt(self, prompt) -> torch.Tensor:
        h, w = self._hw
        return self.harness.score_on_state(self._single_state(self._active), prompt, h, w)

    def score_text(self, word) -> torch.Tensor:
        from .base import Sam3Prompt
        return self.score_prompt(Sam3Prompt(text=word))

    def _lf_for_specs(self, specs):
        """Class specs -> language features [32,C,256] and mask [C,32], cached per run."""
        key = tuple(("t", s["text"]) if "text" in s else ("p", id(s["lf"])) for s in specs)
        if getattr(self, "_spec_key", None) == key:
            return self._spec_lf, self._spec_lm
        model = self.harness.model
        C = len(specs)
        cols, masks = [None] * C, [None] * C
        text_items = [(i, s["text"]) for i, s in enumerate(specs) if "text" in s]
        if text_items:
            tout = model.backbone.forward_text([w for _, w in text_items], device=self.device)
            lf_t, lm_t = tout["language_features"], tout["language_mask"]
            for j, (i, _) in enumerate(text_items):
                cols[i], masks[i] = lf_t[:, j:j + 1, :], lm_t[j:j + 1, :]
        for i, s in enumerate(specs):
            if "lf" in s:
                cols[i], masks[i] = s["lf"].to(self.device), s["lm"].to(self.device)
        self._spec_key = key
        self._spec_lf = torch.cat(cols, dim=1).detach()
        self._spec_lm = torch.cat(masks, dim=0).detach()
        return self._spec_lf, self._spec_lm

    def _ground(self, bo, img_ids, text_ids):
        from sam3.model.data_misc import FindStage
        model = self.harness.model
        fi = FindStage(
            img_ids=torch.as_tensor(img_ids, dtype=torch.long, device=self.device),
            text_ids=torch.as_tensor(text_ids, dtype=torch.long, device=self.device),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None)
        return model.forward_grounding(
            backbone_out=bo, find_input=fi,
            geometric_prompt=model._get_dummy_prompt(num_prompts=len(img_ids)),
            find_target=None)

    def _aggregate_batch(self, out, h, w) -> torch.Tensor:
        """Grounding output -> seg[P,h,w]: instance aggregation, dual head, presence."""
        thd = self.harness.confidence_threshold
        logits = out["pred_logits"]
        pmasks = out["pred_masks"]
        pres = out["presence_logit_dec"].sigmoid()
        obj = (logits.sigmoid() * pres.unsqueeze(1)).squeeze(-1)
        keep = obj > thd
        sem = F.interpolate(out["semantic_seg"].float(), (h, w),
                            mode="bilinear", align_corners=False).sigmoid()
        pres_per = pres.reshape(len(keep), -1).mean(1)
        segs = torch.zeros((len(keep), h, w), device=self.device)
        for i in range(len(keep)):
            ki = keep[i]
            seg = torch.zeros((h, w), device=self.device)
            if ki.any():
                mi = F.interpolate(pmasks[i][ki].unsqueeze(1).float(), (h, w),
                                   mode="bilinear", align_corners=False).sigmoid().squeeze(1)
                seg = (mi * obj[i][ki].view(-1, 1, 1)).amax(0)
            segs[i] = torch.maximum(seg, sem[i, 0]) * pres_per[i]
        return segs

    def score_volume_multi(self, specs, ground_chunk=64) -> torch.Tensor:
        """B encoded images x C classes -> vols[B,C,H,W], grounded in chunks of pairs.

        A spec of {"multi": [spec, ...]} is grounded once per sub-spec and fused by a
        channel max, which is how the comma-separated synonyms in the class files behave.
        """
        h, w = self._hw
        B, C = self.batch, len(specs)
        flat, owner = [], []
        for i, s in enumerate(specs):
            for sub in (s["multi"] if isinstance(s, dict) and "multi" in s else [s]):
                flat.append(sub)
                owner.append(i)
        lf_all, lm_all = self._lf_for_specs(flat)
        bo = dict(self.state["backbone_out"])
        bo["language_features"], bo["language_mask"] = lf_all, lm_all
        pairs = [(b, j) for b in range(B) for j in range(len(flat))]
        vols = torch.zeros((B, C, h, w), device=self.device)
        for s in range(0, len(pairs), ground_chunk):
            chunk = pairs[s:s + ground_chunk]
            out = self._ground(bo, [p[0] for p in chunk], [p[1] for p in chunk])
            for (b, j), seg in zip(chunk, self._aggregate_batch(out, h, w)):
                vols[b, owner[j]] = torch.maximum(vols[b, owner[j]], seg)
        return vols


def assemble_volume_batch(images, scorer: SegEarthScorer, method, class_prompts,
                          seen_ids, unseen_ids, ground_chunk=64) -> torch.Tensor:
    """Query images -> [B, num_cls, H, W]. Enrolled classes take the method's spec."""
    scorer.set_image_batch(images)
    num_cls = len(class_prompts)
    specs = [method.unseen_spec(_data.ISAID_CLASSES[c], class_prompts[c], c) if c in unseen_ids
             else {"text": class_prompts[c]} for c in range(num_cls)]
    return scorer.score_volume_multi(specs, ground_chunk=ground_chunk)


def seen_cache_ok(cache_dir, fold, class_prompts, conf_thd) -> bool:
    import json
    if not cache_dir or fold is None:
        return False
    meta_p = os.path.join(cache_dir, "meta.json")
    fold_d = os.path.join(cache_dir, f"fold{fold}")
    if not (os.path.exists(meta_p) and os.path.isdir(fold_d)):
        return False
    with open(meta_p) as f:
        meta = json.load(f)
    if meta.get("prompts") != list(class_prompts) or abs(meta.get("conf_thd", -1) - conf_thd) > 1e-6:
        print(f"[seen_cache] metadata mismatch, cache not used ({meta_p})", flush=True)
        return False
    return True


def assemble_pred_batch_cached(images, qitems, scorer: SegEarthScorer, method,
                               class_prompts, unseen_ids, cache_dir, fold,
                               prob_thd=0.5, bg_idx=0, ground_chunk=32):
    """Score only the enrolled classes and let them compete with the cached (max, id) maps.

    Equivalent to the full argmax: the classes left on their names always produce the
    same scores, so their per-pixel max and argmax can be precomputed once.
    """
    scorer.set_image_batch(images)
    U = sorted(unseen_ids)
    specs = [method.unseen_spec(_data.ISAID_CLASSES[c], class_prompts[c], c) for c in U]
    vols_u = scorer.score_volume_multi(specs, ground_chunk=ground_chunk)
    fold_d = os.path.join(cache_dir, f"fold{fold}")
    u_t = torch.tensor(U, device=scorer.device)
    preds, extras = [], []
    for i, q in enumerate(qitems):
        z = np.load(os.path.join(fold_d, q.patch_id + ".npz"))
        smax = torch.as_tensor(z["m"], device=scorer.device).float()
        sidx = torch.as_tensor(z["i"], device=scorer.device).long()
        stack = torch.cat([smax.unsqueeze(0), vols_u[i]], dim=0)
        mx, am = stack.max(0)
        pred = torch.where(am == 0, sidx, u_t[(am - 1).clamp(min=0)])
        pred[mx < prob_thd] = bg_idx
        preds.append(pred)
        extras.append(vols_u[i].max(0).values)
    return preds, extras, vols_u, U


def argmax_with_thd(vol, prob_thd=0.5, bg_idx=0) -> torch.Tensor:
    seg_pred = vol.argmax(0)
    seg_pred[vol.max(0).values < prob_thd] = bg_idx
    return seg_pred


def _iou_metric():
    """mmseg IoUMetric. Needs the mmcv shim, since mmseg pulls in compiled ops on import."""
    from unittest.mock import MagicMock
    import mmcv.utils.ext_loader as _el
    _el.load_ext = lambda name, funcs: MagicMock()
    from mmseg.evaluation import IoUMetric
    return IoUMetric


class AreaAccumulator:
    def __init__(self, num_cls=_data.NUM_CLS, ignore_index=_data.IGNORE_INDEX):
        self.num_cls = num_cls
        self.ignore_index = ignore_index
        self._iu = _iou_metric()
        self.ai = self.au = self.ap = self.al = None

    def update(self, pred, gt):
        pred = torch.as_tensor(pred).cpu()
        gt = torch.as_tensor(gt).long().cpu()
        ai, au, ap, al = self._iu.intersect_and_union(pred, gt, self.num_cls, self.ignore_index)
        if self.ai is None:
            self.ai, self.au, self.ap, self.al = ai, au, ap, al
        else:
            self.ai += ai; self.au += au; self.ap += ap; self.al += al

    def save_npz(self, path, classes):
        np.savez(path,
                 ai=self.ai.numpy(), au=self.au.numpy(),
                 ap=self.ap.numpy(), al=self.al.numpy(),
                 classes=np.array(classes))


def combined_areas(areas_dir):
    fs = sorted(glob.glob(os.path.join(areas_dir, "shard_*.npz")))
    assert fs, f"no shard npz in {areas_dir}"
    ai = au = al = ap = None
    classes = None
    for f in fs:
        z = np.load(f, allow_pickle=True)
        if ai is None:
            ai = z["ai"].astype(np.float64); au = z["au"].astype(np.float64)
            al = z["al"].astype(np.float64); ap = z["ap"].astype(np.float64)
            classes = z["classes"]
        else:
            ai += z["ai"]; au += z["au"]; al += z["al"]; ap += z["ap"]
    return ai, au, al, ap, classes


def split_miou(areas_dir, fold):
    """mIoU of the enrolled classes against the ones left on their names."""
    ai, au, al, ap, classes = combined_areas(areas_dir)
    iou = np.where(au > 0, ai / np.maximum(au, 1e-9), np.nan)
    seen_ids, unseen_ids = _data.fold_split(fold)
    lines = [f"--- set {fold}, background excluded ---"]
    if unseen_ids:
        u = np.nanmean([iou[c] for c in sorted(unseen_ids)]) * 100
        lines.append("enrolled mIoU = %.2f  (%s)" % (
            u, ", ".join(f"{_data.ISAID_CLASSES[c]}:{iou[c]*100:.1f}" for c in sorted(unseen_ids))))
    if seen_ids:
        s = np.nanmean([iou[c] for c in sorted(seen_ids)]) * 100
        lines.append("retained mIoU = %.2f" % s)
    return "\n".join(lines)
