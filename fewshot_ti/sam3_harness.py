"""SegEarth-OV3 / SAM3 inference wrapper.

Mirrors SegEarthOV3Segmentation._inference_single_view, with one extension: a class can
be specified either by text or by a precomputed language feature (the learned token).

The SAM3 used here is the SegEarth-OV3 fork, not the stock package. Only the fork
produces object_score, semantic_mask_logits and presence_score, so build() puts the
fork at the front of sys.path.

With checkpoint_path left at None the fork pulls the weights from the Hugging Face cache,
downloading them once. Set it to reuse a copy that already exists somewhere else.

OVSS post-processing, fixed:
  1) instance aggregation : seg = max_inst(mask_logits * object_score)
  2) dual-head fusion     : seg = max(seg, semantic_mask_logits)
  3) presence filtering   : seg = seg * presence_score
"""
from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn.functional as F


class Sam3Harness:
    def __init__(
        self,
        segearth_ov3_root: str = "repos/SegEarth-OV-3",
        bpe_path: str = "repos/SegEarth-OV-3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
        checkpoint_path: str | None = None,
        device: str = "cuda",
        confidence_threshold: float = 0.4,
        use_sem_seg: bool = True,
        use_presence_score: bool = True,
        use_transformer_decoder: bool = True,
    ):
        self.segearth_ov3_root = segearth_ov3_root
        self.bpe_path = bpe_path
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.use_sem_seg = use_sem_seg
        self.use_presence_score = use_presence_score
        self.use_transformer_decoder = use_transformer_decoder
        self.model = None
        self.processor = None

    def build(self) -> "Sam3Harness":
        if self.segearth_ov3_root not in sys.path:
            sys.path.insert(0, self.segearth_ov3_root)     # fork must win over any stock sam3
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.model = build_sam3_image_model(
            bpe_path=self.bpe_path,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
        )
        self.processor = Sam3Processor(
            self.model, confidence_threshold=self.confidence_threshold, device=self.device
        )
        return self

    def set_image(self, image: Any):
        assert self.processor is not None, "call build() first"
        return self.processor.set_image(image)

    def score_on_state(self, state, prompt, h: int, w: int) -> torch.Tensor:
        """Score one class on an already-encoded image -> seg_logits[H,W]."""
        seg_logits = torch.zeros((h, w), device=self.device)
        self.processor.reset_all_prompts(state)

        lang_feats = getattr(prompt, "lang_features", None)
        if lang_feats is not None:
            # inject the learned token embedding, bypassing set_text_prompt
            state["backbone_out"].update(
                {"language_features": lang_feats, "language_mask": prompt.lang_mask}
            )
            if "geometric_prompt" not in state:
                state["geometric_prompt"] = self.model._get_dummy_prompt()
            state = self.processor._forward_grounding(state)
        elif prompt.text is not None:
            state = self.processor.set_text_prompt(state=state, prompt=prompt.text)

        return self._aggregate(state, h, w, seg_logits)

    def _aggregate(self, state, h, w, seg_logits) -> torch.Tensor:
        if (self.use_transformer_decoder and state.get("masks_logits") is not None
                and state["masks_logits"].shape[0] > 0):
            for inst_id in range(state["masks_logits"].shape[0]):
                inst = state["masks_logits"][inst_id].squeeze()
                score = state["object_score"][inst_id]
                if inst.shape != (h, w):
                    inst = F.interpolate(inst.view(1, 1, *inst.shape), size=(h, w),
                                         mode="bilinear", align_corners=False).squeeze()
                seg_logits = torch.max(seg_logits, inst * score)

        if self.use_sem_seg and state.get("semantic_mask_logits") is not None:
            sem = state["semantic_mask_logits"]
            if sem.shape != (h, w):
                sem = F.interpolate(sem, size=(h, w), mode="bilinear", align_corners=False).squeeze()
            seg_logits = torch.max(seg_logits, sem)

        if self.use_presence_score and state.get("presence_score") is not None:
            seg_logits = seg_logits * state["presence_score"]
        return seg_logits
