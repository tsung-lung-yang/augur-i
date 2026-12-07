"""Foresight targets computed from what the policy sees at evaluation time (LOG-010).

Shared by scripts/fs_log.py (imagination error during closed-loop evaluation), scripts/o1_test.py
and scripts/test_p041b.py. Every function reproduces the registered target of LOG-005 / LOG-007:

  t3  t3_target(policy, emb) with emb = vlm_with_expert.embed_image(main image), computed with the
      EMA LoRA weights. Evaluation checkpoints have the online LoRA merged into the weights, so
      EmaMerged temporarily replaces each merged projection W0 + s B A by W0 + s B_ema A_ema
      (augur_lora.safetensors keeps both; s = lora_alpha / lora_r from augur_train.json).
  t2  layer_norm of frozen DINOv2 ViT-B/14 patch features, 224 px input, quadrant-pooled.
  t5  RAFT-small flow from the frame to its 1 s future, 8x8 average pool / width, quadrant tokens,
      standardised with the module's LIBERO statistics.
The policy's main image arrives resized to 512 px and scaled to [-1, 1] (SmolVLA prepare_images);
it is mapped back to [0, 1] and resized to the 256 px the caches were built from (antialiased)
before DINOv2 and RAFT. This resize is the only difference from the cached pipeline.
"""
import contextlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def to256(img_m11):
    x = (img_m11.float() + 1) / 2
    if x.shape[-1] != 256:
        x = F.interpolate(x, size=(256, 256), mode="bilinear", antialias=True, align_corners=False)
    return x.clamp(0, 1)


def grid_pool(tokens, g):
    """(B, n, D) row-major sqrt(n) x sqrt(n) grid -> (B, g*g, D) block means (LOG-069)."""
    b, n, d = tokens.shape
    s = int(math.isqrt(n))
    k = s // g
    return tokens.view(b, g, k, g, k, d).mean((2, 4)).reshape(b, g * g, d)


class EmaMerged:
    """Swap merged online-LoRA projection weights for EMA-LoRA ones (t3 targets)."""

    def __init__(self, policy, ckpt_dir):
        from safetensors.torch import load_file

        p = Path(ckpt_dir)
        info = json.load(open(p / "augur_train.json"))
        s = float(info["lora_alpha"]) / float(info["lora_r"])
        sd = load_file(str(p / "augur_lora.safetensors"))
        vwe = policy.model.vlm_with_expert
        self.pairs = []
        for k in sd:
            if not (k.startswith("online.") and k.endswith(".lora_A")):
                continue
            name = k[len("online."):-len(".lora_A")]
            a_on, b_on = sd[k], sd[f"online.{name}.lora_B"]
            a_em, b_em = sd[f"ema.{name}.lora_A"], sd[f"ema.{name}.lora_B"]
            mod = vwe.get_submodule(name)
            w = mod.weight
            delta = s * (b_em.float() @ a_em.float() - b_on.float() @ a_on.float())
            self.pairs.append((mod, (w.data.float() + delta.to(w.device)).to(w.dtype)))
        assert self.pairs, f"no LoRA tensors in {p / 'augur_lora.safetensors'}"

    @contextlib.contextmanager
    def __call__(self):
        saved = [m.weight.data for m, _ in self.pairs]
        try:
            for m, w in self.pairs:
                m.weight.data = w
            yield
        finally:
            for (m, _), w in zip(self.pairs, saved):
                m.weight.data = w


class Targets:
    """target(images_list) for one policy: (B, K, d) float32 targets of the CURRENT main frame
    (t2, t3), or flow(prev, now) for t5."""

    def __init__(self, policy, ckpt_dir, device=None):
        import augur_foresight as AF

        self.AF, self.policy, self.fs = AF, policy, policy.model.augur
        self.target = self.fs.target
        self.dev = device or next(policy.parameters()).device
        if self.target == "t3":
            self.ema = EmaMerged(policy, ckpt_dir)
        elif self.target == "t2":
            from transformers import AutoModel

            self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(self.dev).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev)[None, :, None, None]
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev)[None, :, None, None]
        else:
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            w = Raft_Small_Weights.DEFAULT
            self.raft = raft_small(weights=w).to(self.dev).eval()
            self.tf = w.transforms()

    @torch.no_grad()
    def frame_target(self, main_img):
        """t2 / t3: target of the frame itself. main_img: policy-prepared (B, 3, H, W) in [-1, 1]."""
        if self.target == "t3":
            vwe = self.policy.model.vlm_with_expert
            with self.ema():
                emb = vwe.embed_image(main_img)
                return self.AF.t3_target(self.policy, emb).float()
        x = to256(main_img)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        h = self.dino(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 1:].float()
        b, n, d = h.shape
        q = self.AF.quadrant_pool(h)  # 16x16 patches -> 2x2 quadrants of 8x8
        return self.AF.t2_target(q)

    @torch.no_grad()
    def frame_both(self, main_img):
        """LOG-069 (design D2), t3 only: (target (B, 4, d), rich (B, 16, d)) of the frame from one VLM pass.
        rich keeps a 4x4 grid of the same token outputs (the target pools them to 2x2 quadrants), layer-normed."""
        assert self.target == "t3", "rich features are defined for t3 targets only"
        vwe = self.policy.model.vlm_with_expert
        with self.ema():
            emb = vwe.embed_image(main_img)
            m, fs = self.policy.model, self.fs
            x = emb.to(next(m.parameters()).dtype) * math.sqrt(fs.hidden)
            b, n, _ = x.shape
            att2d = torch.ones(b, n, n, dtype=torch.bool, device=x.device)
            pos = torch.arange(n, device=x.device)[None].expand(b, -1)
            with fs.ema_swap(m):
                outs, _ = vwe.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                      inputs_embeds=[x, None], use_cache=True)
            h = outs[0].float()
        tgt = F.layer_norm(self.AF.quadrant_pool(h), (fs.hidden,))
        return tgt, F.layer_norm(grid_pool(h, 4), (fs.hidden,))

    @torch.no_grad()
    def flow_target(self, prev256, now256):
        """t5: standardised flow tokens from prev to now; both (B, 3, 256, 256) in [0, 1]."""
        with torch.autocast(device_type="cuda", enabled=False):  # the cache computed flow in float32
            a, b = self.tf(prev256.to(self.dev).float(), now256.to(self.dev).float())
            fl = self.raft(a, b)[-1].float()
        g = F.adaptive_avg_pool2d(fl, 8) / fl.shape[-1]
        g = g.permute(0, 2, 3, 1)
        q = torch.stack([g[:, :4, :4], g[:, :4, 4:], g[:, 4:, :4], g[:, 4:, 4:]], 1).reshape(g.shape[0], 4, 32)
        return self.AF.standardise(self.fs, q.float())
