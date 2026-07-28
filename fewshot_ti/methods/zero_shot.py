"""Zero-shot lower bound: every class is queried with its name, no support used."""
from __future__ import annotations

from ..base import BaseMethod


class ZeroShot(BaseMethod):
    name = "zero_shot"
    requires_training = False

    def score_class(self, scorer, query_image, class_name, class_word, class_idx):
        return scorer.score_text(class_word)
