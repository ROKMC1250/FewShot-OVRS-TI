"""Textual inversion engine on a frozen SegEarth-OV3 / SAM3 model.

Training bypasses `Sam3Processor` (it is @inference_mode) and calls
`model.backbone.forward_image` (cached, no_grad) plus `model.forward_grounding`
directly, so the only leaf that receives gradient is the learnable embedding.
The loss mirrors the inference aggregation in `protocol._aggregate_batch`, with the
hard max over the two read-outs softened by a log-sum-exp at temperature tau.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2


class PseudoEncoder:
    """Runs learnable embeddings through the frozen SAM3 text encoder.

    Reproduces VETextEncoder.forward so that only the learnable rows are spliced in:
    token_embedding -> (+positional) -> causal transformer -> ln_final -> resizer.
    """

    def __init__(self, model, device):
        te = model.backbone.language_backbone
        enc = te.encoder
        self.tok = te.tokenizer
        self.tok_emb = enc.token_embedding
        self.pos = enc.positional_embedding
        self.transformer = enc.transformer
        self.ln_final = enc.ln_final
        self.attn_mask = enc.attn_mask
        self.resizer = te.resizer
        self.ctx = te.context_length
        self.width = enc.width
        self.device = device
        self.sot, self.eot = self.tok.sot_token_id, self.tok.eot_token_id

    def _word_ids(self, word):
        ids = self.tok([word], context_length=self.ctx)[0]
        return [int(t) for t in ids if int(t) not in (0, self.sot, self.eot)]

    def _seeded_randn(self, *shape, word=""):
        """Noise seeded from the word, so repeated runs start identically."""
        import zlib
        g = torch.Generator(device="cpu").manual_seed(zlib.crc32(word.encode()) % (2 ** 31))
        return torch.randn(*shape, generator=g).to(self.device)

    def init_token(self, word, M):
        wids = self._word_ids(word)
        seed = self.tok_emb(torch.tensor(wids, device=self.device)).mean(0).detach()
        return seed.unsqueeze(0).repeat(M, 1) + 0.01 * self._seeded_randn(M, self.width, word=word)

    def init_random(self, M, word=""):
        return 0.02 * self._seeded_randn(M, self.width, word=word)

    def encode(self, learnable, word, form="replace"):
        """Splice the learnable rows into the sequence -> (lf[ctx,1,256], mask[1,ctx])."""
        L = learnable.shape[0]
        if form == "attach":
            wids = self._word_ids(word)
            seq_ids = [self.sot] + wids + [self.eot] * L + [self.eot]
            off = 1 + len(wids)
        else:
            seq_ids = [self.sot] + [self.eot] * L + [self.eot]
            off = 1
        seq_ids = seq_ids[:self.ctx] + [0] * max(0, self.ctx - len(seq_ids))
        ids = torch.tensor(seq_ids[:self.ctx], device=self.device)

        emb = self.tok_emb(ids).clone()
        we = min(self.ctx, off + L)
        emb[off:we] = learnable[:we - off]
        x = (emb + self.pos[:self.ctx]).unsqueeze(0)
        attn = self.attn_mask[:self.ctx, :self.ctx] if self.attn_mask is not None else None
        x = self.ln_final(self.transformer(x, attn_mask=attn))
        lf = self.resizer(x).transpose(0, 1)
        mask = (ids != 0).ne(1).unsqueeze(0)          # True = pad
        return lf, mask


def dihedral_np(arr, t):
    """t in 0..7: rot90 x (t%4), then a horizontal flip when t >= 4."""
    if t % 4:
        arr = np.rot90(arr, t % 4, axes=(0, 1))
    if t >= 4:
        arr = arr[:, ::-1]
    return np.ascontiguousarray(arr)


def cat_tree(items):
    """Concatenate single-image backbone_out trees along the batch dimension."""
    x = items[0]
    if torch.is_tensor(x):
        return torch.cat(items, dim=0)
    if isinstance(x, list):
        return [cat_tree([it[j] for it in items]) for j in range(len(x))]
    if isinstance(x, dict):
        return {k: cat_tree([it[k] for it in items]) for k in x}
    return x


def dice_loss(prob, target, eps=1.0):
    num = 2 * (prob * target).sum((-2, -1)) + eps
    den = prob.sum((-2, -1)) + target.sum((-2, -1)) + eps
    return (1 - num / den).mean()


class TextualTrainer:
    """Optimizes the per-class learnable embedding on a frozen model."""

    def __init__(self, model, processor, device, form="replace",
                 M=2, steps=300, lr=1e-2, tau=0.1,
                 lambda_dice=1.0, lambda_pres=0.5, lambda_neg=0.5, neg_per_step=2,
                 ema_decay=0.99, dihedral=True, train_res=0,
                 conf_thd=0.4, prob_thd=0.5, log_every=25, fit_every=50, init="word"):
        self.model = model
        self.processor = processor
        self.device = device
        self.form = form
        self.M = M
        self.steps, self.lr, self.tau = steps, lr, tau
        self.lambda_dice, self.lambda_pres = lambda_dice, lambda_pres
        self.lambda_neg, self.neg_per_step = lambda_neg, neg_per_step
        self.ema_decay = ema_decay
        self.dihedral = dihedral
        self.train_res = train_res            # 0 = loss at the native semantic_seg resolution
        self.conf_thd, self.prob_thd = conf_thd, prob_thd
        self.log_every, self.fit_every = log_every, fit_every
        self.init = init
        self.enc = PseudoEncoder(model, device)
        self._asserted = False

    def encode_image(self, image):
        """One image -> backbone_out, computed once and reused for every step."""
        arr = np.asarray(image) if not isinstance(image, np.ndarray) else image
        img = self.processor.transform(v2.functional.to_image(arr).to(self.device)).unsqueeze(0)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.model.backbone.forward_image(img)

    def _precompute_pos(self, support):
        T = 8 if self.dihedral else 1
        pos = []
        for s in support:
            arr = np.asarray(s.image)
            variants, masks = [], []
            for t in range(T):
                variants.append(self.encode_image(dihedral_np(arr, t)))
                masks.append(torch.as_tensor(dihedral_np(s.mask, t).astype(np.float32),
                                             device=self.device))
            pos.append({"variants": variants, "masks": masks})
        return pos

    def _ground(self, bo, lf, lm, P):
        from sam3.model.data_misc import FindStage
        bo = dict(bo)
        bo["language_features"], bo["language_mask"] = lf, lm
        fi = FindStage(
            img_ids=torch.arange(P, dtype=torch.long, device=self.device),
            text_ids=torch.zeros(P, dtype=torch.long, device=self.device),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.model.forward_grounding(
                backbone_out=bo, find_input=fi,
                geometric_prompt=self.model._get_dummy_prompt(num_prompts=P),
                find_target=None)

    def _agg_soft(self, out):
        """Softened inference aggregation -> (agg[B,h,w] in [0,1], presence logit[B,1], hw)."""
        sem = out["semantic_seg"]
        hw = sem.shape[-2:]
        if self.train_res:
            hw = (self.train_res, self.train_res)
            sem = F.interpolate(sem.float(), hw, mode="bilinear", align_corners=False)
        pm = out["pred_masks"]
        if pm.shape[-2:] != hw:
            pm = F.interpolate(pm.float(), hw, mode="bilinear", align_corners=False)
        pres_logit = out["presence_logit_dec"].float()
        obj = out["pred_logits"].float().sigmoid().squeeze(-1) * pres_logit.sigmoid()
        inst = (pm.sigmoid() * obj[..., None, None].to(pm.dtype)).amax(1).float()
        sem_prob = sem.float().sigmoid()[:, 0]
        agg = self.tau * torch.logsumexp(torch.stack([inst, sem_prob]) / self.tau, dim=0)
        return agg.clamp(1e-4, 1 - 1e-4), pres_logit, hw

    @torch.no_grad()
    def _agg_hard(self, out, h, w):
        """The exact inference aggregation, mirroring protocol._aggregate_batch."""
        logits, pmasks = out["pred_logits"], out["pred_masks"]
        pres = out["presence_logit_dec"].sigmoid()
        obj = (logits.sigmoid() * pres.unsqueeze(1)).squeeze(-1)
        keep = obj > self.conf_thd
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

    @torch.no_grad()
    def fit_iou(self, pos, lf, lm, res=448):
        """Binary IoU on the support itself, scored the way inference scores."""
        out = self._ground(cat_tree([p["variants"][0] for p in pos]), lf, lm, len(pos))
        segs = self._agg_hard(out, res, res)
        ious = []
        for i, p in enumerate(pos):
            m = F.interpolate(p["masks"][0][None, None], (res, res), mode="nearest")[0, 0] > 0.5
            pred = segs[i] > self.prob_thd
            inter, union = (pred & m).sum().item(), (pred | m).sum().item()
            ious.append(inter / union if union else 1.0)
        return ious

    def text_features(self, word):
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            tout = self.model.backbone.forward_text([word], device=self.device)
        return tout["language_features"].float(), tout["language_mask"]

    def train_class(self, support, word, negatives=None, init_word=None):
        """Fit one class. negatives: [{"bo", "target"[H,W] float}]. Returns (lf, lm, support fit)."""
        pos = self._precompute_pos(support)

        lf_t, lm_t = self.text_features(word)
        fit0 = self.fit_iou(pos, lf_t, lm_t)
        print(f"    [{word}] text-prompt support fit IoU = {np.mean(fit0):.3f} "
              f"({', '.join(f'{x:.2f}' for x in fit0)})", flush=True)

        learnable = nn.Parameter(self.enc.init_random(self.M, word=word) if self.init == "random"
                                 else self.enc.init_token(init_word or word, self.M))
        ema = learnable.detach().clone()
        opt = torch.optim.Adam([learnable], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.steps)
        rng = random.Random(0)
        negatives = negatives or []
        use_neg = self.lambda_neg > 0 and self.neg_per_step > 0 and negatives

        k = len(pos)
        for step in range(self.steps):
            opt.zero_grad()
            ts = [rng.randrange(len(p["variants"])) for p in pos]
            bos = [p["variants"][t] for p, t in zip(pos, ts)]
            negs = rng.sample(negatives, min(self.neg_per_step, len(negatives))) if use_neg else []
            bos += [n["bo"] for n in negs]

            lf, lm = self.enc.encode(learnable, word, self.form)
            out = self._ground(cat_tree(bos), lf, lm, len(bos))
            agg, pres_logit, hw = self._agg_soft(out)
            if not self._asserted:
                assert agg.requires_grad, "no gradient reaches the aggregation"
                self._asserted = True

            m_pos = torch.stack([
                F.interpolate(p["masks"][t][None, None], hw, mode="nearest")[0, 0]
                for p, t in zip(pos, ts)])
            L_bce = F.binary_cross_entropy(agg[:k], m_pos)
            L_dice = dice_loss(agg[:k], m_pos)
            # presence is supervised on its own: folding it into the product would zero the
            # segmentation gradient whenever presence starts near zero
            L_pres = F.binary_cross_entropy_with_logits(
                pres_logit[:k], torch.ones_like(pres_logit[:k]))
            loss = L_bce + self.lambda_dice * L_dice + self.lambda_pres * L_pres

            L_neg = torch.zeros((), device=self.device)
            if negs:
                m_neg = torch.stack([
                    F.interpolate(n["target"][None, None], hw, mode="nearest")[0, 0]
                    for n in negs])
                present = (m_neg.flatten(1).amax(1, keepdim=True) > 0).float()
                L_neg = (F.binary_cross_entropy(agg[k:], m_neg)
                         + F.binary_cross_entropy_with_logits(pres_logit[k:], present))
                loss = loss + self.lambda_neg * L_neg

            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                ema.mul_(self.ema_decay).add_(learnable.detach(), alpha=1 - self.ema_decay)

            if step == 0 or (step + 1) % self.log_every == 0:
                g = learnable.grad.norm().item() if learnable.grad is not None else 0.0
                msg = (f"    [{word}] step {step+1}/{self.steps} L={loss.item():.4f} "
                       f"(bce {L_bce.item():.3f} dice {L_dice.item():.3f} "
                       f"pres {L_pres.item():.3f} neg {L_neg.item():.3f}) |g|={g:.3f}")
                if step == 0 or (step + 1) % self.fit_every == 0:
                    with torch.no_grad():
                        lf_c, lm_c = self.enc.encode(learnable, word, self.form)
                    msg += f" fit={np.mean(self.fit_iou(pos, lf_c, lm_c)):.3f}"
                print(msg, flush=True)

        with torch.no_grad():
            lf, lm = self.enc.encode(ema, word, self.form)
            fit_e = self.fit_iou(pos, lf, lm)
        print(f"    [{word}] final EMA support fit IoU = {np.mean(fit_e):.3f} "
              f"({', '.join(f'{x:.2f}' for x in fit_e)})", flush=True)
        return lf.detach(), lm.detach(), float(np.mean(fit_e))
