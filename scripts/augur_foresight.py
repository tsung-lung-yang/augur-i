"""AUGUR-I foresight module for LeRobot SmolVLA (targets x modes; LOG-005).

Installs K learnable foresight query tokens at the end of the VLM prefix (after the
state token). Queries attend to images, language and state; nothing in the prefix
attends to them, and the action expert is masked from them in every layer, so the
action pathway never reads the raw query states.

  mode "tr" (training-time): a head maps the query outputs to z_hat (K vectors in the
      target space); the foresight loss trains LoRA + queries + head. The action suffix is
      masked from the queries and keeps the position ids it would have without them, so
      with the same weights a TR model's actions equal those of a model without
      foresight tokens (verified by test_foresight.py).
  mode "tt" (test-time): z_hat is projected to K conditioning tokens placed before the
      action tokens in the expert suffix; the expert generates actions while attending
      to its own imagined future. Training uses the model's own z_hat (not the true
      future), so training and inference match.

Targets (one 1-second-ahead target per query, the 2x2 quadrants of the main camera):
  "t3"  JEPA latent: the future main-camera image embedding (frozen SigLIP + connector,
        cached) passed through the VLM text layers with EMA LoRA weights, mean-pooled per
        quadrant, then layer-normed. d = VLM hidden size.
  "t2"  DINO features (LOG-007): frozen DINOv2 ViT-B/14 patch features of the future main-camera
        frame (cached), mean-pooled per quadrant, then layer-normed. d = 768.
  "t5"  low-resolution optical flow: RAFT flow (t -> t+1 s), 8x8 grid, 4x4x2 per quadrant,
        standardised with cached dataset statistics. d = 32.
Loss: mean squared error over valid samples (future inside the episode / clip).
"""
import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_DIMS = {"t5": 32, "t2": 768}


class Foresight(nn.Module):
    def __init__(self, hidden: int, expert_hidden: int, target: str, mode: str, k: int = 4, ema_tau: float = 0.996,
                 gated: bool = False, unc: bool = False, prog: bool = False):
        super().__init__()
        self.prog = bool(prog)
        self.gated = bool(gated) and mode == "tt"
        self.unc = bool(unc) and mode == "tt"
        assert target in ("t2", "t3", "t5") and mode in ("tr", "tt")
        self.target, self.mode, self.k, self.hidden, self.ema_tau = target, mode, k, hidden, ema_tau
        d = hidden if target == "t3" else TARGET_DIMS[target]
        self.d = d
        self.queries = nn.Parameter(torch.randn(k, hidden) * 0.02)
        self.head = nn.Sequential(nn.Linear(hidden, 1024), nn.GELU(), nn.Linear(1024, d))
        if mode == "tt":
            self.cond_proj = nn.Linear(d, expert_hidden)
            self.cond_pos = nn.Parameter(torch.zeros(k, expert_hidden))
            if self.gated:
                self.gate = nn.Parameter(torch.zeros(1))
            if self.unc:  # candidate C4 (unregistered until LOG-011): uncertainty-gated imagination
                self.unc_head = nn.Linear(hidden, 1)
                self.unc_theta = nn.Parameter(torch.full((1,), UNC_THETA0))
        if self.prog:  # LOG-059 direction B: episode progress (phase in [0, 1]) read from a (K, d) future
            self.prog_head = nn.Sequential(nn.Linear(k * d, 256), nn.GELU(), nn.Linear(256, 1))
        self.register_buffer("tgt_mean", torch.zeros(d), persistent=True)
        self.register_buffer("tgt_std", torch.ones(d), persistent=True)
        # runtime state (not saved)
        self._cond = None
        self._keep = None  # (B,) bool: which samples keep their conditioning tokens (None = all)
        self._w = None  # (B,) imagination weight from the predicted foresight error (unc only)
        self._mix = None  # O2 (LOG-016), training only: (mask (B,), true target) -> condition on the truth
        self.last_ehat = None
        self._q0 = None
        self.last_pred = None
        self.ema = {}
        # LOG-059 (batch 3), training only; None in every other run:
        self._zcond = None       # condition the expert on this z instead of its own z_hat (direct-path loss)
        self._force_keep = None  # reuse a given keep mask (second view of the same samples)
        self.last_v = None       # last predicted flow velocity v_t (B, T, A)
        self._fm = None          # (actions, noise, time) of the last training forward

    # ---- prediction / conditioning
    def predict(self, h_q):
        return self.head(h_q.float())

    def progress(self, z):
        """LOG-059 direction B: predicted episode phase in [0, 1] of a (B, K, d) future."""
        return torch.sigmoid(self.prog_head(z.float().flatten(1))).squeeze(-1)

    def set_unc(self, h_q):
        """unc: predicted foresight error e_hat >= 0 from the query outputs, and the per-sample
        imagination weight w = sigmoid((theta - e_hat) / tau), e_hat detached in w."""
        if not self.unc:
            self._w = None
            return
        e = F.softplus(self.unc_head(h_q.float().mean(1))).squeeze(-1)
        self.last_ehat = e
        self._w = torch.sigmoid((self.unc_theta - e.detach()) / UNC_TAU)

    def cond_source(self, z_hat):
        """O2 (LOG-016): during training, samples in the mask are conditioned on the true future
        instead of the imagined one. z_hat itself (and the foresight loss) is unchanged."""
        if self._mix is None or not self.training:
            return z_hat
        m, t = self._mix
        return torch.where(m[:, None, None], t.to(z_hat.dtype), z_hat)

    def cond_tokens(self, z_hat, dtype):
        t = self.cond_proj(z_hat) + self.cond_pos[None]
        if self.gated:
            t = t * self.gate
        if self._w is not None:
            t = t * self._w[:, None, None].to(t.dtype)
        return t.to(dtype)

    def set_keep(self, b, device):
        """Per-sample keep mask for the conditioning tokens (dropout in training, TT_OFF in eval)."""
        if self.mode != "tt":
            self._keep = None
        elif self._force_keep is not None:
            self._keep = self._force_keep
        elif TT_OFF:
            self._keep = torch.zeros(b, dtype=torch.bool, device=device)
        elif self.training and COND_DROPOUT > 0:
            self._keep = torch.rand(b, device=device) >= COND_DROPOUT
        else:
            self._keep = None

    # ---- EMA of the LoRA weights (target encoder for t3)
    def lora_params(self, model):
        return {n: p for n, p in model.vlm_with_expert.named_parameters() if ".lora_" in n}

    @torch.no_grad()
    def ema_init(self, model):
        self.ema = {n: p.detach().clone() for n, p in self.lora_params(model).items()}

    @torch.no_grad()
    def ema_update(self, model):
        if not self.ema:
            return self.ema_init(model)
        for n, p in self.lora_params(model).items():
            self.ema[n].mul_(self.ema_tau).add_(p.detach(), alpha=1 - self.ema_tau)

    @contextlib.contextmanager
    def ema_swap(self, model):
        if not self.ema:
            self.ema_init(model)
        params = self.lora_params(model)
        saved = {n: p.data for n, p in params.items()}
        try:
            for n, p in params.items():
                p.data = self.ema[n].to(p.device, p.dtype)
            yield
        finally:
            for n, p in params.items():
                p.data = saved[n]


def quadrant_pool(tokens):
    """(B, 64, D) row-major 8x8 grid -> (B, 4, D): TL, TR, BL, BR means."""
    b, n, d = tokens.shape
    s = int(math.isqrt(n))
    g = tokens.view(b, s, s, d)
    h = s // 2
    return torch.stack([g[:, :h, :h].mean((1, 2)), g[:, :h, h:].mean((1, 2)),
                        g[:, h:, :h].mean((1, 2)), g[:, h:, h:].mean((1, 2))], dim=1)


import os as _os

# LOG-007: TT training through the KV cache (one prefix pass). Set AUGUR_TT_CACHED=0 for the
# original two-pass implementation (used for T3-TT seed 0); the two are numerically equivalent
# (scripts/test_tt_cached.py).
TT_CACHED_TRAINING = _os.environ.get("AUGUR_TT_CACHED", "1") == "1"
# D-line version 1 (LOG-008 Section 6-4, LOG-009): gated imagination with dropout.
#   AUGUR_GATE=1          conditioning tokens are multiplied by a learnable scalar g, initialised at 0
#   AUGUR_COND_DROPOUT=p  in training, each sample's conditioning tokens are masked out (attention
#                         padding) with probability p, so the model also learns to act without them
#   AUGUR_TT_OFF=1        evaluation only: mask the conditioning tokens for every sample (the same
#                         model acting without imagination; a paired diagnostic)
COND_DROPOUT = float(_os.environ.get("AUGUR_COND_DROPOUT", "0"))
TT_OFF = _os.environ.get("AUGUR_TT_OFF", "0") == "1"
# Analysis only (LOG-010): ZHAT_HOOK(z_hat, images) -> z_hat is called in sample_actions after the
# foresight head, before the conditioning tokens are built (scripts/fs_log.py logs the imagination
# error during evaluation; scripts/o1_test.py replaces z_hat by the true or a shuffled future).
# None in every registered training and evaluation.
ZHAT_HOOK = None
# Analysis only (LOG-019, test A): AUGUR_ZNOISE=s adds s * sd(z) * N(0, 1) to the imagined future at
# evaluation (sample_actions), from a dedicated generator so the policy's own random numbers are
# untouched. 0 in every registered run.
ZNOISE = float(_os.environ.get("AUGUR_ZNOISE", "0"))
_ZGEN = {}
# Analysis only (LOG-040, path B direction check of LOG-027 Section 5 / LOG-037 Section 4): at
# evaluation, every call shifts each sample's imagined future by AUGUR_ZDIR_SIZE (absolute norm) along
# a unit direction drawn per sample from a dedicated generator:
#   AUGUR_ZDIR_MODE=sk    a random unit vector inside the subspace whose orthonormal rows are stored in
#                         AUGUR_ZDIR (.npy, k x D; the sensitive subspace S_k of the model)
#   AUGUR_ZDIR_MODE=rand  a random unit vector of the full D-dimensional space (equal norm)
# Unset in every registered training and evaluation.
ZDIR = _os.environ.get("AUGUR_ZDIR", "")
ZDIR_SIZE = float(_os.environ.get("AUGUR_ZDIR_SIZE", "0"))
ZDIR_MODE = _os.environ.get("AUGUR_ZDIR_MODE", "sk")
_ZDIR = {}
# LOG-059 (batch 3), path B training (LOG-022, LOG-027 Section 5, LOG-037 Section 4): during TT training, each
# sample's conditioning (not z_hat itself, so the foresight loss is unchanged) is shifted, with probability
# 0.5, by AUGUR_ZPERT_SIZE along a random unit direction inside the subspace AUGUR_ZPERT_BASIS (k x D, S_k).
# Unset in every other run; never active at evaluation.
ZPERT = _os.environ.get("AUGUR_ZPERT_BASIS", "")
ZPERT_SIZE = float(_os.environ.get("AUGUR_ZPERT_SIZE", "0"))
_ZPERT = {}


def zpert(z, training):
    if not (ZPERT and ZPERT_SIZE > 0 and training):
        return z
    import numpy as _np
    st = _ZPERT.get(z.device)
    if st is None:
        b = torch.as_tensor(_np.load(ZPERT), dtype=torch.float32, device=z.device)
        assert b.shape[1] == z[0].numel(), f"AUGUR_ZPERT_BASIS has D={b.shape[1]}, z_hat has {z[0].numel()}"
        st = _ZPERT[z.device] = (b, torch.Generator(device=z.device).manual_seed(20261206))
    b, g = st
    n = z.shape[0]
    shifted = zdir_shift(z, b, ZPERT_SIZE, "sk", g)
    m = torch.rand(n, generator=g, device=z.device) < 0.5
    return torch.where(m[:, None, None], shifted, z)


def zdir_shift(z_hat, basis, size, mode, gen):
    """Shift each row of z_hat by `size` along a random unit direction (in span(basis) or in R^D)."""
    import torch
    n = z_hat.shape[0]
    flat = z_hat.reshape(n, -1).float()
    if mode == "sk":
        g = torch.randn((n, basis.shape[0]), generator=gen, device=flat.device, dtype=torch.float32)
        u = g @ basis
    else:
        u = torch.randn(flat.shape, generator=gen, device=flat.device, dtype=torch.float32)
    u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (flat + size * u).reshape(z_hat.shape).to(z_hat.dtype)
# Candidate C4 (not registered; LOG-011 if used): uncertainty-gated imagination, AUGUR_UNC in
# train_augur.py. theta starts at AUGUR_UNC_THETA (default 0: imagination almost off at the start,
# as for the zero gate); tau = AUGUR_UNC_TAU.
UNC_THETA0 = float(_os.environ.get("AUGUR_UNC_THETA", "0"))
UNC_TAU = float(_os.environ.get("AUGUR_UNC_TAU", "0.05"))


def install(policy, target: str, mode: str, k: int = 4, gated: bool = False, unc: bool = False, prog: bool = False):
    """Attach Foresight to policy.model and patch its prefix/suffix/forward/inference."""
    import lerobot.policies.smolvla.modeling_smolvla as M

    m = policy.model
    vwe = m.vlm_with_expert
    hidden = vwe.config.text_config.hidden_size
    fs = Foresight(hidden, vwe.expert_hidden_size, target, mode, k, gated=gated, unc=unc, prog=prog).to(next(m.parameters()).device)
    m.augur = fs
    orig_prefix, orig_suffix = m.embed_prefix, m.embed_suffix
    chunk = m.config.chunk_size

    def embed_prefix(images, img_masks, lang_tokens, lang_masks, state=None):
        embs, pad, att = orig_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        b = embs.shape[0]
        q = (fs.queries * math.sqrt(hidden)).to(embs.dtype)[None].expand(b, -1, -1)
        fs._q0 = embs.shape[1]
        qatt = torch.zeros(b, k, dtype=att.dtype, device=att.device)
        qatt[:, 0] = True
        return (torch.cat([embs, q], 1),
                torch.cat([pad, torch.ones(b, k, dtype=pad.dtype, device=pad.device)], 1),
                torch.cat([att, qatt], 1))

    def embed_suffix(noisy_actions, timestep):
        embs, pad, att = orig_suffix(noisy_actions, timestep)
        if fs.mode == "tt" and fs._cond is not None:
            b = embs.shape[0]
            catt = torch.zeros(b, k, dtype=att.dtype, device=att.device)
            catt[:, 0] = 1
            embs = torch.cat([fs._cond.to(embs.dtype), embs], 1)
            cpad = torch.ones(b, k, dtype=pad.dtype, device=pad.device)
            if fs._keep is not None:
                cpad = cpad & fs._keep[:, None].to(pad.dtype) if pad.dtype == torch.bool else cpad * fs._keep[:, None].to(pad.dtype)
            pad = torch.cat([cpad, pad], 1)
            att = torch.cat([catt, att], 1)
        return embs, pad, att

    def prefix_only(prefix_embs, prefix_pad, prefix_att):
        att2d = M.make_att_2d_masks(prefix_pad, prefix_att)
        pos = torch.cumsum(prefix_pad, dim=1) - 1
        outs, cache = vwe.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                  inputs_embeds=[prefix_embs, None], use_cache=True)
        return outs[0], cache

    def queries_of(prefix_out):
        return prefix_out[:, fs._q0: fs._q0 + k]

    def forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
        if noise is None:
            noise = m.sample_noise(actions.shape, actions.device)
        if time is None:
            time = m.sample_time(actions.shape[0], actions.device)
        fs._fm = (actions, noise, time)
        te = time[:, None, None]
        x_t = te * noise + (1 - te) * actions
        u_t = noise - actions
        prefix_embs, prefix_pad, prefix_att = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        lp = prefix_embs.shape[1]
        z_hat = None
        fs.set_keep(prefix_embs.shape[0], prefix_embs.device)
        if fs.mode == "tt" and TT_CACHED_TRAINING:
            # LOG-007: one prefix pass that fills the KV cache (with gradients), then the suffix
            # attends to the cached prefix -- the same computation as the full pass below
            # (prefix tokens never attend to the suffix), with one prefix pass instead of two.
            p_out, cache = prefix_only(prefix_embs, prefix_pad, prefix_att)
            z_hat = fs.predict(queries_of(p_out))
            fs.set_unc(queries_of(p_out))
            fs.last_pred = z_hat
            zc = fs._zcond if fs._zcond is not None else zpert(fs.cond_source(z_hat), fs.training)
            fs._cond = fs.cond_tokens(zc, prefix_embs.dtype)
            try:
                suffix_embs, suffix_pad, suffix_att = m.embed_suffix(x_t, time)
            finally:
                fs._cond = None
            b, sl = suffix_pad.shape
            p2d = prefix_pad[:, None, :].expand(b, sl, lp).clone()
            p2d[:, :, fs._q0:lp] = False
            s2d = M.make_att_2d_masks(suffix_pad, suffix_att)
            full = torch.cat([p2d, s2d], dim=2)
            pos = (torch.sum(prefix_pad, dim=-1)[:, None] - k) + torch.cumsum(suffix_pad, dim=1) - 1
            outs, _ = vwe.forward(attention_mask=full, position_ids=pos, past_key_values=cache,
                                  inputs_embeds=[None, suffix_embs], use_cache=True)
            suffix_out = outs[1][:, -chunk:].to(dtype=torch.float32)
            v_t = m.action_out_proj(suffix_out)
            fs.last_v = v_t
            return F.mse_loss(u_t, v_t, reduction="none")
        if fs.mode == "tt":
            p_out, _ = prefix_only(prefix_embs, prefix_pad, prefix_att)
            z_hat = fs.predict(queries_of(p_out))
            fs.set_unc(queries_of(p_out))
            zc = fs._zcond if fs._zcond is not None else zpert(fs.cond_source(z_hat), fs.training)
            fs._cond = fs.cond_tokens(zc, prefix_embs.dtype)
        try:
            suffix_embs, suffix_pad, suffix_att = m.embed_suffix(x_t, time)
        finally:
            fs._cond = None
        pad = torch.cat([prefix_pad, suffix_pad], 1)
        att = torch.cat([prefix_att, suffix_att], 1)
        att2d = M.make_att_2d_masks(pad, att)
        att2d[:, lp:, fs._q0:lp] = False
        pos = torch.cumsum(pad, dim=1) - 1
        pos[:, lp:] -= k  # the suffix is numbered as if the queries were absent
        (p_out2, suffix_out), _ = vwe.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                              inputs_embeds=[prefix_embs, suffix_embs], use_cache=False)
        if z_hat is None:
            z_hat = fs.predict(queries_of(p_out2))
        fs.last_pred = z_hat
        suffix_out = suffix_out[:, -chunk:].to(dtype=torch.float32)
        v_t = m.action_out_proj(suffix_out)
        fs.last_v = v_t
        return F.mse_loss(u_t, v_t, reduction="none")

    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        bsize, device = state.shape[0], state.device
        if noise is None:
            noise = m.sample_noise((bsize, m.config.chunk_size, m.config.max_action_dim), device)
        prefix_embs, prefix_pad, prefix_att = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        p_out, cache = prefix_only(prefix_embs, prefix_pad, prefix_att)
        z_hat = fs.predict(queries_of(p_out))
        if fs.mode == "tt":
            fs.set_unc(queries_of(p_out))
        if ZHAT_HOOK is not None:  # analysis only (LOG-010): log or replace the imagined future
            z_hat = ZHAT_HOOK(z_hat, images)
        if ZNOISE > 0 and fs.mode == "tt":  # analysis only (LOG-019 test A)
            g = _ZGEN.get(z_hat.device)
            if g is None:
                g = _ZGEN[z_hat.device] = torch.Generator(device=z_hat.device).manual_seed(20261129)
            eps = torch.randn(z_hat.shape, generator=g, device=z_hat.device, dtype=torch.float32)
            z_hat = z_hat + (ZNOISE * z_hat.float().std() * eps).to(z_hat.dtype)
        if ZDIR and ZDIR_SIZE > 0 and fs.mode == "tt":  # analysis only (LOG-040, path B check)
            st = _ZDIR.get(z_hat.device)
            if st is None:
                import numpy as _np
                b = torch.as_tensor(_np.load(ZDIR), dtype=torch.float32, device=z_hat.device)
                assert b.shape[1] == z_hat[0].numel(), f"AUGUR_ZDIR basis has D={b.shape[1]}, z_hat has {z_hat[0].numel()}"
                st = _ZDIR[z_hat.device] = (b, torch.Generator(device=z_hat.device).manual_seed(20261205))
            z_hat = zdir_shift(z_hat, st[0], ZDIR_SIZE, ZDIR_MODE, st[1])
        fs.last_pred = z_hat
        fs.set_keep(bsize, device)
        fs._cond = fs.cond_tokens(z_hat, prefix_embs.dtype) if fs.mode == "tt" else None
        try:
            return M.euler_integrate(
                lambda x, t: m.denoise_step(x_t=x, prefix_pad_masks=prefix_pad, past_key_values=cache, timestep=t),
                noise, m.config.num_steps, rtc_processor=m.rtc_processor, rtc_enabled=m._rtc_enabled(),
                inference_delay=kwargs.get("inference_delay"), prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
                execution_horizon=kwargs.get("execution_horizon"),
            )
        finally:
            fs._cond = None

    def denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
        suffix_embs, suffix_pad, suffix_att = m.embed_suffix(x_t, timestep)
        sl, b, pl = suffix_pad.shape[1], prefix_pad_masks.shape[0], prefix_pad_masks.shape[1]
        p2d = prefix_pad_masks[:, None, :].expand(b, sl, pl).clone()
        p2d[:, :, fs._q0:pl] = False
        s2d = M.make_att_2d_masks(suffix_pad, suffix_att)
        full = torch.cat([p2d, s2d], dim=2)
        pos = (torch.sum(prefix_pad_masks, dim=-1)[:, None] - k) + torch.cumsum(suffix_pad, dim=1) - 1
        outs, _ = vwe.forward(attention_mask=full, position_ids=pos, past_key_values=past_key_values,
                              inputs_embeds=[None, suffix_embs], use_cache=m.config.use_cache)
        if past_key_values is not None:
            past_key_values.crop(pl)
        out = outs[1][:, -chunk:].to(dtype=torch.float32)
        return m.action_out_proj(out)

    m.embed_prefix, m.embed_suffix = embed_prefix, embed_suffix
    m.forward, m.sample_actions, m.denoise_step = forward, sample_actions, denoise_step
    m.augur_prefix_only = prefix_only
    return fs


# ---------------------------------------------------------------- targets and losses
@torch.no_grad()
def t3_target(policy, future_emb):
    """future_emb: (B, 64, D) cached main-camera image embedding (before the sqrt(D) scale)."""
    m, fs = policy.model, policy.model.augur
    vwe = m.vlm_with_expert
    x = future_emb.to(next(m.parameters()).dtype) * math.sqrt(fs.hidden)
    b, n, _ = x.shape
    att2d = torch.ones(b, n, n, dtype=torch.bool, device=x.device)
    pos = torch.arange(n, device=x.device)[None].expand(b, -1)
    with fs.ema_swap(m):
        outs, _ = vwe.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                              inputs_embeds=[x, None], use_cache=True)
    return F.layer_norm(quadrant_pool(outs[0].float()), (fs.hidden,))


def t2_target(future_dino):
    """future_dino: (B, 4, 768) cached quadrant-pooled DINOv2 features of the future frame."""
    return F.layer_norm(future_dino.float(), (future_dino.shape[-1],))


def standardise(fs, target):
    return (target.float() - fs.tgt_mean) / fs.tgt_std


def foresight_loss(fs, target, valid=None):
    """MSE between fs.last_pred (B, K, d) and target (B, K, d), over valid samples."""
    pred = fs.last_pred
    per = ((pred - target.to(pred.dtype)) ** 2).mean(dim=(1, 2))
    if valid is None:
        return per.mean()
    v = valid.to(per.dtype)
    return (per * v).sum() / v.sum().clamp(min=1.0)


def foresight_error(pred, target):
    """Registered foresight error: cosine distance per sample, averaged over the K tokens."""
    return (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).mean(dim=-1)


# ---------------------------------------------------------------- checkpoints
def save_augur(fs, model, save_directory, info):
    """Write the foresight module (augur.safetensors) and the online / EMA LoRA tensors
    (augur_lora.safetensors, needed only to recompute t3 targets) next to a merged checkpoint."""
    from safetensors.torch import save_file

    d = str(save_directory)
    save_file({k: v.detach().contiguous().cpu() for k, v in fs.state_dict().items()}, f"{d}/augur.safetensors")
    lora = {f"online.{n}": p.detach().float().contiguous().cpu() for n, p in fs.lora_params(model).items()}
    lora.update({f"ema.{n}": t.detach().float().contiguous().cpu() for n, t in fs.ema.items()})
    if lora:
        save_file(lora, f"{d}/augur_lora.safetensors")
    return {"target": fs.target, "mode": fs.mode, "k": fs.k, **info}


def load_for_eval(policy, path):
    """If a fine-tuned checkpoint directory carries a foresight module, install it on the loaded
    policy (whose LoRA is already merged) and load its weights. Returns the module or None."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    p = Path(path)
    j = p / "augur_train.json"
    if not j.exists():
        return None
    info = json.load(open(j))
    if info.get("target", "none") in (None, "none"):
        return None
    fs = install(policy, info["target"], info["mode"], int(info.get("k", 4)), gated=bool(info.get("gated", False)),
                 unc=bool(info.get("unc", False)),
                 # LOG-061: batch-3 checkpoints keep the switch under "remedy" (top level from LOG-061 on)
                 prog=bool(info.get("prog", (info.get("remedy") or {}).get("prog", False))))
    fs.load_state_dict(load_file(str(p / "augur.safetensors")), strict=True)
    fs.eval()
    return fs
