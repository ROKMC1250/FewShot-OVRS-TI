"""Textual inversion: learn M pseudo-word embeddings per class on a frozen model.

Only the input embeddings are optimized; the text encoder, image encoder, fusion and
decoder stay frozen. At inference the learned token replaces the class name and the
support is discarded, so the query is text only.
"""
from __future__ import annotations

import os

import torch

from .. import data
from ..base import BaseMethod, Sam3Prompt
from ._textual import TextualTrainer


class TextualInversion(BaseMethod):
    name = "ti"
    requires_training = True

    def __init__(self, M=2, form="replace", steps=300, lr=1e-2, tau=0.1,
                 lambda_dice=1.0, lambda_pres=0.5, lambda_neg=0.5, neg_per_step=2,
                 ema_decay=0.99, dihedral=True, train_res=0, init="word", **_):
        self.tokens = {}
        self.fits = {}          # class -> support fit IoU, saved alongside the tokens
        self.token_cache = None
        self.kw = dict(M=M, form=form, steps=steps, lr=lr, tau=tau,
                       lambda_dice=lambda_dice, lambda_pres=lambda_pres,
                       lambda_neg=lambda_neg, neg_per_step=neg_per_step,
                       ema_decay=ema_decay, dihedral=dihedral,
                       train_res=train_res, init=init)

    def build(self, scorer=None, device="cuda"):
        super().build(scorer, device)
        self.model = scorer.harness.model
        self.processor = scorer.harness.processor
        for p in self.model.parameters():
            p.requires_grad_(False)

    def train(self, support_by_class, unseen_classes):
        if self.token_cache and os.path.exists(self.token_cache):
            blob = torch.load(self.token_cache, map_location=self.device)
            self.tokens = {k: (v[0].to(self.device), v[1].to(self.device)) for k, v in blob.items()}
            self.fits = {k: float(v[2]) for k, v in blob.items() if len(v) > 2}
            print(f"[ti] loaded tokens for {sorted(self.tokens)} from {self.token_cache}", flush=True)
            return

        trainer = TextualTrainer(self.model, self.processor, self.device, **self.kw)
        cls_meta = getattr(self, "cls_meta", None)      # set by the generic runner
        gt_loader = getattr(self, "gt_loader", data.load_gt)

        # cross-class negatives: the support of the other enrolled classes, encoded once
        pool = {}
        if self.kw["lambda_neg"] > 0 and self.kw["neg_per_step"] > 0 and len(unseen_classes) > 1:
            for cname in unseen_classes:
                for s in support_by_class.get(cname, []):
                    if s.patch_id not in pool and s.gt_path is not None:
                        pool[s.patch_id] = {"bo": trainer.encode_image(s.image),
                                            "gt": gt_loader(s.gt_path)}
            print(f"[ti] negative pool: {len(pool)} images", flush=True)

        for cname in unseen_classes:
            if cls_meta and cname in cls_meta:
                cidx, word = cls_meta[cname]
            else:
                cidx = data.ISAID_CLASSES.index(cname)
                word = data.ISAID_PROMPTS[cidx]
            support = support_by_class[cname]
            own = {s.patch_id for s in support}
            negs = [{"bo": v["bo"],
                     "target": torch.as_tensor((v["gt"] == cidx).astype("float32"),
                                               device=self.device)}
                    for pid, v in pool.items() if pid not in own]
            print(f"[ti] fitting {cname} (word='{word}', k={len(support)}, neg={len(negs)})",
                  flush=True)
            lf, lm, fit = trainer.train_class(support, word, negatives=negs)
            self.tokens[cname] = (lf, lm)
            self.fits[cname] = fit

        if self.token_cache:
            os.makedirs(os.path.dirname(self.token_cache) or ".", exist_ok=True)
            torch.save({k: (v[0].cpu(), v[1].cpu(), self.fits.get(k, -1.0))
                        for k, v in self.tokens.items()}, self.token_cache)

    def unseen_spec(self, class_name, class_word, class_idx):
        if class_name in self.tokens:
            lf, lm = self.tokens[class_name]
            return {"lf": lf, "lm": lm}
        return {"text": class_word}

    def score_class(self, scorer, query_image, class_name, class_word, class_idx):
        if class_name in self.tokens:
            lf, lm = self.tokens[class_name]
            return scorer.score_prompt(Sam3Prompt(lang_features=lf, lang_mask=lm))
        return scorer.score_text(class_word)
