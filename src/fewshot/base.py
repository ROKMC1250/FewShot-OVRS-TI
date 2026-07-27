"""Method interface: given a query image, produce a score map for each enrolled class.

Classes left on their names and the background channel are filled by the shared
SegEarth-OV3 text path, and one full-vocabulary argmax is applied on top.
"""
from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class SupportExample:
    image: Any                       # PIL.Image, RGB
    mask: np.ndarray                 # binary HxW uint8, 1 = target class
    class_name: str
    patch_id: str | None = None
    gt_path: str | None = None       # full label map, used by the cross-class negative


@dataclass
class Sam3Prompt:
    """What a method hands to SegEarthScorer for one class."""
    text: str | None = None
    lang_features: Any = None        # learned token embedding [seq, 1, 256]
    lang_mask: Any = None            # [1, seq]


class BaseMethod(ABC):
    name: str = "base"
    requires_training: bool = False

    def build(self, scorer=None, device: str = "cuda") -> None:
        self.scorer = scorer
        self.device = device

    def train(self, support_by_class: dict[str, list[SupportExample]],
              unseen_classes: list[str]) -> None:
        if self.requires_training:
            raise NotImplementedError(f"{self.name}.train()")

    def setup_class(self, support: list[SupportExample], class_name: str) -> None:
        return None

    def score_class(self, scorer, query_image, class_name: str,
                    class_word: str, class_idx: int) -> torch.Tensor:
        """Score map [H,W] for one class, on an image the scorer already encoded."""
        return scorer.score_text(class_word)

    def unseen_spec(self, class_name: str, class_word: str, class_idx: int) -> dict:
        """Class spec for batched grounding: {"text": ...} or {"lf": ..., "lm": ...}."""
        return {"text": class_word}
