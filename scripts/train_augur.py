"""AUGUR-I training entry point (T0 and, later, the foresight conditions).

Runs LeRobot's lerobot-train unchanged except for three hooks:
  1. LoRA on the VLM text layers (attention projections) of SmolVLA. The vision
     encoder stays frozen; the action expert trains as in the stock recipe.
     Checkpoints are saved with LoRA merged into the base weights, so a saved
     model is a plain SmolVLA that lerobot-eval / scripts/eval_mixed.py can load.
  2. Base augmentation from LOG-003 section 5, applied on GPU to every training
     batch after LeRobot's preprocessor: random shift (replicate-pad then crop),
     colour jitter (brightness, contrast, saturation, hue, in that fixed order),
     each camera sampled independently; state dropout sets the normalised state
     vector of a sample to 0 (the dataset mean) with probability p.
  3. Optional foresight (LOG-005; AUGUR_TARGET != none): installs scripts/augur_foresight.py,
     optionally initialised from a foresight pretraining checkpoint, and adds
     AUGUR_LAMBDA * foresight loss to the action loss. Targets come from the cache of
     scripts/foresight_cache.py, looked up by the dataset row index of each sample (the
     preprocessor is wrapped to carry it through). For t3 the EMA LoRA is updated after
     every optimiser step. Saved checkpoints stay plain merged SmolVLA weights plus
     augur.safetensors (foresight module) and augur_lora.safetensors (online/EMA LoRA);
     scripts/eval_mixed.py installs the module when augur_train.json names a target.
  Data, optimiser, LR schedule and checkpointing are LeRobot's.

Environment variables (defaults are the registered settings):
  AUGUR_AUG          base | strong | none      (LOG-003 sections 5 and 6)
  AUGUR_LORA_R       LoRA rank, default 16
  AUGUR_LORA_ALPHA   LoRA alpha, default 2 * rank
  AUGUR_LORA_TARGETS comma list, default q_proj,k_proj,v_proj,o_proj
  AUGUR_TARGET       none | t2 | t3 | t5           (default none = T0)
  AUGUR_MODE         tr | tt                       (default tr)
  AUGUR_K            foresight tokens, default 4
  AUGUR_LAMBDA       foresight loss weight, default 0.1
  AUGUR_INIT         foresight pretraining checkpoint (final.pt), default none
  AUGUR_CACHE        foresight cache directory, default ~/augur/data/foresight_cache
Remedy switches (LOG-008, C-line round 1; all off by default, so registered conditions are unchanged):
  AUGUR_FS_DETACH    1 = the foresight loss does not update the backbone LoRA ("no backbone update
                     from foresight"); queries, head and TT conditioning still learn from it, and the
                     action loss still updates LoRA as usual
  AUGUR_DRIFT        drift penalty strength as a fraction (e.g. 0.1): adds lambda_d * D, where
                     D = sum over LoRA projections of ||scale * B @ A||_F^2 (the backbone change), and
                     lambda_d = AUGUR_DRIFT * AUGUR_DRIFT_LREF / D_ref, D_ref = D of the reference run
                     AUGUR_DRIFT_REF (its augur_lora.safetensors). So at the reference run's final drift
                     the penalty equals AUGUR_DRIFT x the reference action loss.
  AUGUR_DRIFT_REF    augur_lora.safetensors of the reference run (T3-TR seed 0)
  AUGUR_DRIFT_LREF   reference final training loss, default 0.364 (T3-TR seed 0, last 2,000 steps)
  AUGUR_INVAR        appearance-invariance weight (e.g. 1.0): adds lambda * w * MSE(z_hat(view 2),
                     stop-grad z_hat), view 2 = the same samples with an extra strong colour jitter
                     (brightness/contrast/saturation 0.5, hue 0.1; no shift), on the first
                     AUGUR_INVAR_FRAC (default 0.5) of the batch
  AUGUR_GATE         1 = gated imagination (D-line version 1, LOG-009): TT conditioning tokens are
                     multiplied by a learnable scalar initialised at 0
  AUGUR_COND_DROPOUT probability of masking a sample's TT conditioning tokens in training (LOG-009)
  AUGUR_HORIZON      foresight horizon in frames: 10 (registered, 1 s) or 5 (C6 test, 0.5 s; t2/t3
                     only; reads libero_future_h5.npy / libero_valid_h5.npy made by
                     scripts/make_horizon_cache.py)
  AUGUR_T0C          T0-C (LOG-003 Section 5; no foresight target): weight of an observation-consistency
                     loss, 1 - cos between the prefix hidden states of an extra appearance-jittered view
                     and of the training view (stop-grad), mean over prefix tokens, on the first
                     AUGUR_INVAR_FRAC of the batch; added as weight x 0.1 (the foresight lambda scale)
  AUGUR_INVAR_VIEW   how view 2 is made: "jitter" (default, colour only) or "randconv" (random
                     convolution, Xu et al. 2021: a random k x k colour filter, k in {1,3,5,7},
                     min-max rescaled and mixed with the image by a random weight; changes
                     textures as well as colours, aimed at the background-texture axis)
Batch-3 switches (LOG-059; all off by default, so every earlier condition is unchanged):
  AUGUR_ACTINV       C line, action-space invariance (with AUGUR_INVAR): adds lambda * w * MSE between the flow
                     velocity predicted from view 2 and the stop-grad velocity of the training view, with the
                     same noisy actions, time and keep mask, over the real action dimensions; one extra full
                     pass on view 2 also gives z_hat(view 2) for AUGUR_INVAR (no second prefix pass)
  AUGUR_TWOPATH      D line (TT only), both paths guarded inside a subspace: lambda * w * (
                     ||P (z_hat(view 2) - sg z_hat)||^2 / k  +  MSE(v(view 2 | sg z_hat), sg v) ), i.e. the
                     imagination may not move inside span(P) and, with the clean imagination held fixed,
                     the actions may not move with the image (the direct path of L1)
  AUGUR_TWOPATH_BASIS  k x D orthonormal rows (.npy): S_k, or "random:<k>:<seed>" for the equal-size control
  AUGUR_INVAR_DETACH 1 = the invariance term (AUGUR_INVAR) does not update the backbone LoRA (mechanism check)
  AUGUR_PROG         direction B (TT only): progress-aware foresight, weight w x lambda on
                     MSE(h(z*_future), phase_future) + MSE(h(z_hat), phase_future), h = a small progress head;
                     phase = frame / (episode length - 1) of the 1 s future frame
  AUGUR_ZPERT_BASIS / AUGUR_ZPERT_SIZE  path B training: see augur_foresight.py
All other arguments are lerobot-train arguments, e.g.
  python scripts/train_augur.py --policy.type=smolvla --policy.load_vlm_weights=true \
    --policy.push_to_hub=false --policy.use_amp=true --dataset.repo_id=lerobot/libero \
    --dataset.video_backend=torchcodec --batch_size=32 --steps=60000 --save_freq=5000 \
    --log_freq=100 --num_workers=8 --wandb.enable=false --seed=0 --output_dir=runs/train/t0_curve_s0
Resuming from a checkpoint is not supported (saved weights are merged).
"""
import json
import logging
import math
import os
import sys
import types

# LOG-007: in TT runs the CUDA caching allocator's reserved memory creeps to the 12 GB limit and
# the Windows driver then pages GPU memory to system RAM (2-3x slower). expandable_segments made it
# worse under WSL (T5-TT slow from the first steps), so it is not used; instead the cache is
# released every AUGUR_EMPTY_CACHE steps (default 500). Neither changes any computation.

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF

AUG_PRESETS = {
    "base": dict(pad=12, brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05, state_p=0.3),
    "strong": dict(pad=24, brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1, state_p=0.5),
    "none": None,
}
AUG_NAME = os.environ.get("AUGUR_AUG", "base")
AUG = AUG_PRESETS[AUG_NAME]
LORA_R = int(os.environ.get("AUGUR_LORA_R", "16"))
LORA_ALPHA = float(os.environ.get("AUGUR_LORA_ALPHA", str(2 * LORA_R)))
LORA_TARGETS = os.environ.get("AUGUR_LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj").split(",")
FS_TARGET = os.environ.get("AUGUR_TARGET", "none")
FS_MODE = os.environ.get("AUGUR_MODE", "tr")
FS_K = int(os.environ.get("AUGUR_K", "4"))
FS_LAMBDA = float(os.environ.get("AUGUR_LAMBDA", "0.1"))
FS_INIT = os.environ.get("AUGUR_INIT", "")
FS_CACHE = os.path.expanduser(os.environ.get("AUGUR_CACHE", "~/augur/data/foresight_cache"))
FS_DETACH = os.environ.get("AUGUR_FS_DETACH", "0") == "1"
DRIFT_FRAC = float(os.environ.get("AUGUR_DRIFT", "0"))
DRIFT_REF = os.environ.get("AUGUR_DRIFT_REF", "")
DRIFT_LREF = float(os.environ.get("AUGUR_DRIFT_LREF", "0.364"))
INVAR_W = float(os.environ.get("AUGUR_INVAR", "0"))
INVAR_FRAC = float(os.environ.get("AUGUR_INVAR_FRAC", "0.5"))
INVAR_JITTER = dict(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1)
INVAR_VIEW = os.environ.get("AUGUR_INVAR_VIEW", "jitter")
GATED = os.environ.get("AUGUR_GATE", "0") == "1"
HORIZON = int(os.environ.get("AUGUR_HORIZON", "10"))
T0C_W = float(os.environ.get("AUGUR_T0C", "0"))
ACTINV_W = float(os.environ.get("AUGUR_ACTINV", "0"))
TWOPATH_W = float(os.environ.get("AUGUR_TWOPATH", "0"))
TWOPATH_BASIS = os.environ.get("AUGUR_TWOPATH_BASIS", "")
INVAR_DETACH = os.environ.get("AUGUR_INVAR_DETACH", "0") == "1"
PROG_W = float(os.environ.get("AUGUR_PROG", "0"))
ZPERT_ON = bool(os.environ.get("AUGUR_ZPERT_BASIS", "")) and float(os.environ.get("AUGUR_ZPERT_SIZE", "0")) > 0
# Candidates for after the round-1 diagnoses (NOT registered; each needs LOG-011 or later before it runs):
#   AUGUR_PCGRAD=1        C1: per-tensor PCGrad on LoRA -- where the foresight gradient of a LoRA tensor
#                         conflicts with its action gradient (negative dot product), the conflicting
#                         component along the action gradient is removed (Yu et al. 2020, per tensor)
#   AUGUR_LANG_CONTRAST=w C3: language-contrastive foresight -- the foresight made with another sample's
#                         instruction must be worse than with the real one by AUGUR_LANG_MARGIN
#                         (hinge on the target MSE), on AUGUR_INVAR_FRAC of the batch; added as w x lambda
#   AUGUR_UNC=w           C4 (TT only): uncertainty-gated imagination -- a head predicts the foresight error
#                         (trained to the measured error, weight w x lambda) and scales the conditioning
#                         tokens by sigmoid((theta - e_hat) / tau) (augur_foresight.py)
PCGRAD = os.environ.get("AUGUR_PCGRAD", "0") == "1"
LANG_W = float(os.environ.get("AUGUR_LANG_CONTRAST", "0"))
LANG_MARGIN = float(os.environ.get("AUGUR_LANG_MARGIN", "0.1"))
UNC_W = float(os.environ.get("AUGUR_UNC", "0"))
# O2 (LOG-016; analysis, not a candidate): AUGUR_MIX_TRUE=p, TT only -- in training, each sample whose
# 1 s future exists is conditioned on the TRUE future target with probability p (own imagination
# otherwise), so the action expert learns to use accurate foresight. Evaluation is unchanged.
MIX_P = float(os.environ.get("AUGUR_MIX_TRUE", "0"))
assert not (MIX_P > 0 and FS_MODE != "tt"), "AUGUR_MIX_TRUE needs TT mode"
assert not (PCGRAD and os.environ.get("AUGUR_FS_DETACH", "0") == "1"), "PCGrad and detach exclude each other"
assert not (UNC_W > 0 and FS_MODE != "tt"), "AUGUR_UNC needs TT mode"
assert not (FS_TARGET == "none" and (PCGRAD or LANG_W > 0 or UNC_W > 0)), "candidates need a foresight target"
assert HORIZON in (5, 10)
assert HORIZON == 10 or FS_TARGET in ("t2", "t3"), "AUGUR_HORIZON=5 needs a t2 or t3 target (t5 flow is cached at 1 s)"
assert not (GATED and FS_MODE != "tt"), "AUGUR_GATE needs TT mode"
assert not (T0C_W > 0 and FS_TARGET != "none"), "AUGUR_T0C is the no-foresight control"
assert INVAR_VIEW in ("jitter", "randconv")
assert FS_TARGET in ("none", "t2", "t3", "t5") and FS_MODE in ("tr", "tt")
assert not (FS_TARGET == "none" and (FS_DETACH or INVAR_W > 0)), "detach / invariance need a foresight target"
assert not (ACTINV_W > 0 and INVAR_W <= 0), "AUGUR_ACTINV is added to m_invar (needs AUGUR_INVAR)"
assert not (TWOPATH_W > 0 and (FS_MODE != "tt" or not TWOPATH_BASIS)), "AUGUR_TWOPATH needs TT mode and a basis"
assert not (TWOPATH_W > 0 and (INVAR_W > 0 or GATED)), "AUGUR_TWOPATH is its own D-line method"
assert not (INVAR_DETACH and (INVAR_W <= 0 or FS_DETACH or PCGRAD or ACTINV_W > 0)), "AUGUR_INVAR_DETACH: m_invar only"
assert not (PROG_W > 0 and FS_MODE != "tt"), "AUGUR_PROG needs TT mode (its scorer reads the imagination)"
assert not (ZPERT_ON and FS_MODE != "tt"), "AUGUR_ZPERT needs TT mode"
assert not ((ACTINV_W > 0 or TWOPATH_W > 0) and MIX_P > 0), "batch-3 view-2 losses exclude O2"
_FS = {}  # runtime state of the foresight module: fs, reader arrays


# ----------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Linear):
    """nn.Linear that keeps the original `weight`/`bias` names and adds a low-rank update."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        nn.Module.__init__(self)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale

    @torch.no_grad()
    def merged_weight(self):
        w = self.weight.float() + self.scale * (self.lora_B @ self.lora_A)
        return w.to(self.weight.dtype).contiguous()


def inject_lora(policy) -> int:
    text = policy.model.vlm_with_expert.get_vlm_model().text_model
    n = 0
    for layer in text.layers:
        attn = layer.self_attn
        for name in LORA_TARGETS:
            base = getattr(attn, name)
            if isinstance(base, LoRALinear):
                continue
            setattr(attn, name, LoRALinear(base, LORA_R, LORA_ALPHA))
            n += 1
    return n


def _save_merged(self, save_directory, state_dict=None):
    """Save a plain SmolVLA state dict: LoRA merged into weight, lora_* tensors dropped."""
    sd = {k: v for k, v in self.state_dict().items()
          if ".lora_A" not in k and ".lora_B" not in k and not k.startswith("model.augur.")}
    for name, m in self.named_modules():
        if isinstance(m, LoRALinear):
            sd[f"{name}.weight"] = m.merged_weight()
    sd = {k: v.detach().contiguous() for k, v in sd.items()}
    type(self)._save_pretrained(self, save_directory, state_dict=sd)
    info = {"aug": AUG_NAME, "aug_params": AUG, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "lora_targets": LORA_TARGETS, "lora_merged": True, "target": "none",
            "gated": GATED, "unc": UNC_W > 0, "prog": PROG_W > 0, "remedy": remedy_info()}
    if "fs" in _FS:
        import augur_foresight as AF

        info = {**info, **AF.save_augur(_FS["fs"], self.model, save_directory,
                                        {"lambda": FS_LAMBDA, "init": FS_INIT or None, "cache": FS_CACHE})}
    with open(os.path.join(str(save_directory), "augur_train.json"), "w") as f:
        json.dump(info, f, indent=1)


# ----------------------------------------------------------------------------- augmentation
def _shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    n, _, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    rows = oy[:, None] + torch.arange(h, device=x.device)[None, :]
    cols = ox[:, None] + torch.arange(w, device=x.device)[None, :]
    idx = torch.arange(n, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[idx, rows[:, :, None], cols[:, None, :]]
    return out.permute(0, 3, 1, 2).contiguous()


def _uniform(n, mag, device):
    return 1.0 + (torch.rand(n, device=device) * 2 - 1) * mag


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _jitter(x: torch.Tensor, a: dict) -> torch.Tensor:
    n = x.shape[0]
    f = _uniform(n, a["brightness"], x.device).view(n, 1, 1, 1)
    x = (x * f).clamp(0, 1)
    f = _uniform(n, a["contrast"], x.device).view(n, 1, 1, 1)
    m = _gray(x).mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * f + m).clamp(0, 1)
    f = _uniform(n, a["saturation"], x.device).view(n, 1, 1, 1)
    g = _gray(x)
    x = ((x - g) * f + g).clamp(0, 1)
    hs = (torch.rand(n) * 2 - 1) * a["hue"]
    x = torch.stack([TF.adjust_hue(x[i], float(hs[i])) for i in range(n)])
    return x


def augment_batch(batch: dict) -> dict:
    if AUG is None:
        return batch
    for k in list(batch.keys()):
        if not k.startswith("observation.images.") or k.endswith("_padding_mask"):
            continue
        v = batch[k]
        if not torch.is_tensor(v) or v.ndim not in (4, 5):
            continue
        shape = v.shape
        x = v.reshape(-1, *shape[-3:]).float()
        x = _jitter(_shift(x, AUG["pad"]), AUG)
        batch[k] = x.reshape(shape).to(v.dtype)
    s = batch.get("observation.state")
    if torch.is_tensor(s) and AUG["state_p"] > 0:
        drop = torch.rand(s.shape[0], device=s.device) < AUG["state_p"]
        s = s.clone()
        s[drop] = 0
        batch["observation.state"] = s
    return batch


# ----------------------------------------------------------------------------- foresight
def setup_foresight(policy):
    """Install the foresight module, load the pretraining checkpoint, open the target cache."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import augur_foresight as AF

    fs = AF.install(policy, FS_TARGET, FS_MODE, k=FS_K, gated=GATED, unc=UNC_W > 0, prog=PROG_W > 0)
    dev = next(policy.parameters()).device
    if FS_TARGET == "t5":
        st = json.load(open(os.path.join(FS_CACHE, "flow_stats.json")))["libero"]
        fs.tgt_mean.copy_(torch.tensor(st["mean"]))
        fs.tgt_std.copy_(torch.tensor(st["std"]))
    msg = "no pretraining"
    if FS_INIT:
        ck = torch.load(FS_INIT, map_location="cpu", weights_only=False)
        named = dict(policy.named_parameters())
        missing = [n for n in named if ".lora_" in n and n not in ck["lora"]]
        assert not missing, f"pretraining checkpoint lacks LoRA tensors: {missing[:3]}"
        with torch.no_grad():
            for n, t in ck["lora"].items():
                named[n].copy_(t)
        res = fs.load_state_dict(ck["augur"], strict=False)
        allowed = {"cond_proj.weight", "cond_proj.bias", "cond_pos", "gate", "unc_head.weight", "unc_head.bias", "unc_theta",
                   "prog_head.0.weight", "prog_head.0.bias", "prog_head.2.weight", "prog_head.2.bias"}
        assert set(res.missing_keys) <= allowed and not res.unexpected_keys, res
        fs.ema = {n: t.to(dev) for n, t in ck["ema"].items()} if ck["ema"] else {}
        assert ck["args"]["target"] == FS_TARGET and ck["args"]["k"] == FS_K, "pretraining target/K mismatch"
        msg = f"init {FS_INIT} (step {ck['step']}, data {ck['args']['data']})"
    if not fs.ema:
        fs.ema_init(policy.model)
    suf = "" if HORIZON == 10 else f"_h{HORIZON}"
    rd = {"fut": np.load(os.path.join(FS_CACHE, f"libero_future{suf}.npy")),
          "valid": np.load(os.path.join(FS_CACHE, f"libero_valid{suf}.npy"))}
    assert (rd["fut"] >= 0).all(), "LIBERO foresight cache incomplete"
    arr_name = {"t2": "libero_dino.npy", "t3": "libero_emb.npy", "t5": "libero_flow.npy"}[FS_TARGET]
    rd["arr"] = np.load(os.path.join(FS_CACHE, arr_name), mmap_mode="r")
    if PROG_W > 0:
        rd["phase"] = phase_of_rows(len(rd["valid"]))
    if TWOPATH_W > 0:
        _FS["P"] = load_basis(TWOPATH_BASIS, fs.k * fs.d, dev)
    _FS.update(fs=fs, AF=AF, reader=rd, dev=dev)
    orig_forward = policy.forward

    def forward_with_foresight(self, batch, noise=None, time=None, reduction="mean"):
        pre = None
        if MIX_P > 0 and self.training and "augur_index" in batch:  # O2: targets first, then mix
            pre = foresight_targets(batch["augur_index"])
            m = pre[1] & (torch.rand(pre[1].shape[0], device=pre[1].device) < MIX_P)
            fs._mix = (m, pre[0].detach())
        try:
            loss, d = orig_forward(batch, noise=noise, time=time, reduction=reduction)
        finally:
            fs._mix_last = fs._mix
            fs._mix = None
        if not self.training or "augur_index" not in batch:
            return loss, d
        tgt, valid = pre if pre is not None else foresight_targets(batch["augur_index"])
        if pre is not None:
            d["mix_share"] = float(fs._mix_last[0].float().mean())
        z_hat = fs.last_pred
        fl = AF.foresight_loss(fs, tgt, valid)
        aux = FS_LAMBDA * fl
        with torch.no_grad():
            fe = AF.foresight_error(z_hat, tgt)
            d["foresight_loss"] = float(fl)
            d["foresight_err"] = float(fe[valid].mean()) if bool(valid.any()) else float("nan")
        if INVAR_W > 0 and ACTINV_W > 0:  # LOG-059 C line: one extra full pass on view 2
            inv, act = view2_losses(self, batch, z_hat)
            aux = aux + FS_LAMBDA * INVAR_W * inv + FS_LAMBDA * ACTINV_W * act
            d["invar_loss"] = float(inv.detach())
            d["actinv_loss"] = float(act.detach())
        elif INVAR_W > 0:
            inv = invariance_loss(self, batch, z_hat)
            aux = aux + FS_LAMBDA * INVAR_W * inv
            d["invar_loss"] = float(inv.detach())
            if INVAR_DETACH and torch.is_grad_enabled():  # LOG-059: the invariance term does not reach LoRA
                ps = _FS["lora_list"]
                gs = torch.autograd.grad(FS_LAMBDA * INVAR_W * inv, ps, retain_graph=True, allow_unused=True)
                _FS["sub"] = {id(p): g.detach() for p, g in zip(ps, gs) if g is not None}
        if TWOPATH_W > 0:  # LOG-059 D line: both paths inside the subspace
            lz, la = view2_losses(self, batch, z_hat, twopath=True)
            aux = aux + FS_LAMBDA * TWOPATH_W * (lz + la)
            d["twopath_z"] = float(lz.detach())
            d["twopath_a"] = float(la.detach())
        if PROG_W > 0:  # LOG-059 direction B
            lp = progress_loss(fs, batch["augur_index"], tgt, z_hat, valid)
            aux = aux + FS_LAMBDA * PROG_W * lp
            d["prog_loss"] = float(lp.detach())
        if LANG_W > 0:
            lc = lang_contrast_loss(self, batch, tgt, valid, z_hat)
            aux = aux + FS_LAMBDA * LANG_W * lc
            d["lang_contrast"] = float(lc.detach())
        if UNC_W > 0:
            v = valid.float()
            lu = (((fs.last_ehat - fe.detach().float()) ** 2) * v).sum() / v.sum().clamp(min=1.0)
            aux = aux + FS_LAMBDA * UNC_W * lu
            d["unc_loss"] = float(lu.detach())
            d["unc_w"] = float(fs._w.detach().mean()) if fs._w is not None else float("nan")
            d["unc_theta"] = float(fs.unc_theta.detach())
        if PCGRAD:  # share of LoRA tensors whose foresight gradient conflicted, previous step
            if _FS.get("pc_n"):
                _FS["pc_last"] = _FS["pc_conf"] / _FS["pc_n"]
                _FS["pc_n"], _FS["pc_conf"] = 0, 0
            d["pcgrad_conflict"] = _FS.get("pc_last", float("nan"))
        if (FS_DETACH or PCGRAD) and torch.is_grad_enabled():
            # remove the foresight terms' gradient from LoRA: compute it now, subtract it in the
            # parameter hooks when the full backward reaches LoRA (registered in setup_foresight)
            ps = _FS["lora_list"]
            gs = torch.autograd.grad(aux, ps, retain_graph=True, allow_unused=True)
            _FS["sub"] = {id(p): g.detach() for p, g in zip(ps, gs) if g is not None}
        return loss + aux, d

    policy.forward = types.MethodType(forward_with_foresight, policy)
    if FS_DETACH or PCGRAD or INVAR_DETACH:
        _FS["lora_list"] = [p for n, p in policy.named_parameters() if ".lora_" in n and p.requires_grad]
        _FS["sub"] = {}
        _FS["pc_n"], _FS["pc_conf"] = 0, 0

        def _make_hook(p):
            def hook(grad):
                g = _FS["sub"].pop(id(p), None)
                if g is None:
                    return grad
                g = g.to(grad.dtype)
                if FS_DETACH or INVAR_DETACH:
                    return grad - g
                # PCGrad per tensor: foresight part g, action part a = grad - g
                a = grad - g
                dot = (g.float() * a.float()).sum()
                _FS["pc_n"] += 1
                if dot < 0:
                    _FS["pc_conf"] += 1
                    grad = grad - (dot / (a.float().pow(2).sum() + 1e-20)).to(grad.dtype) * a
                return grad
            return hook

        for p in _FS["lora_list"]:
            p.register_hook(_make_hook(p))
        msg += ("; remedy: foresight does not update LoRA" if FS_DETACH else
                "; LOG-059: the invariance term does not update LoRA" if INVAR_DETACH else "; candidate: per-tensor PCGrad on LoRA")
    if LANG_W > 0:
        msg += f"; candidate: language-contrastive foresight w={LANG_W} margin={LANG_MARGIN}"
    if UNC_W > 0:
        msg += f"; candidate: uncertainty-gated imagination w={UNC_W}"
    if MIX_P > 0:
        msg += f"; O2: conditioned on the true future with p={MIX_P} in training"
    if INVAR_W > 0:
        msg += f"; remedy: appearance invariance w={INVAR_W} on {INVAR_FRAC:.0%} of the batch, view {INVAR_VIEW}"
    if ACTINV_W > 0:
        msg += f"; LOG-059 C line: action-space invariance w={ACTINV_W}"
    if TWOPATH_W > 0:
        msg += f"; LOG-059 D line: two paths w={TWOPATH_W}, basis {TWOPATH_BASIS} (k={_FS['P'].shape[0]})"
    if PROG_W > 0:
        msg += f"; LOG-059 direction B: progress-aware foresight w={PROG_W}"
    if ZPERT_ON:
        msg += f"; LOG-059 path B: conditioning shift {os.environ['AUGUR_ZPERT_SIZE']} inside {os.environ['AUGUR_ZPERT_BASIS']}"
    return fs, msg


def lang_contrast_loss(policy, batch, tgt, valid, z_hat):
    """Candidate C3: hinge(MSE(z_real, tgt) - MSE(z_other_instruction, tgt) + margin) on the first
    INVAR_FRAC of the batch; the other instruction is the next sample's (samples whose instruction
    tokens are identical to it are left out). Both foresight passes keep their gradients."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    fs, m = _FS["fs"], policy.model
    b = batch["observation.state"].shape[0]
    n = max(2, int(round(b * INVAR_FRAC)))
    b1 = {k: (v[:n] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == b else v) for k, v in batch.items()}
    lt, lm = b1[OBS_LANGUAGE_TOKENS], b1[OBS_LANGUAGE_ATTENTION_MASK]
    perm = torch.roll(torch.arange(n, device=lt.device), 1)
    lb = lm.bool()
    same = ((lt == lt[perm]) | ~lb).all(dim=1) & (lb == lb[perm]).all(dim=1)
    differs = ~same
    images, img_masks = policy.prepare_images(b1)
    state = policy.prepare_state(b1)
    pe, pp, pa = m.embed_prefix(images, img_masks, lt[perm], lm[perm], state=state)
    p_out, _ = m.augur_prefix_only(pe, pp, pa)
    z_s = fs.predict(p_out[:, fs._q0: fs._q0 + fs.k])
    t = tgt[:n].float()
    err_r = ((z_hat[:n].float() - t) ** 2).mean(dim=(1, 2))
    err_s = ((z_s.float() - t) ** 2).mean(dim=(1, 2))
    mask = (valid[:n] & differs).float()
    return (torch.relu(err_r - err_s + LANG_MARGIN) * mask).sum() / mask.sum().clamp(min=1.0)


def invariance_loss(policy, batch, z_ref):
    """MSE between foresight predictions of an extra appearance-jittered view and the (stop-grad)
    predictions of the training view, on the first INVAR_FRAC of the batch (LOG-008)."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    fs = _FS["fs"]
    b = batch["observation.state"].shape[0]
    n = max(1, int(round(b * INVAR_FRAC)))
    b2 = {k: (v[:n] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == b else v) for k, v in batch.items()}
    for k in list(b2.keys()):
        v = b2[k]
        if k.startswith("observation.images.") and not k.endswith("_padding_mask") and torch.is_tensor(v) and v.ndim in (4, 5):
            shape = v.shape
            x = v.reshape(-1, *shape[-3:]).float()
            x = _randconv(x) if INVAR_VIEW == "randconv" else _jitter(x, INVAR_JITTER)
            b2[k] = x.reshape(shape).to(v.dtype)
    images, img_masks = policy.prepare_images(b2)
    state = policy.prepare_state(b2)
    m = policy.model
    pe, pp, pa = m.embed_prefix(images, img_masks, b2[OBS_LANGUAGE_TOKENS], b2[OBS_LANGUAGE_ATTENTION_MASK], state=state)
    out, _ = m.augur_prefix_only(pe, pp, pa)
    z2 = fs.predict(out[:, fs._q0: fs._q0 + fs.k])
    return ((z2 - z_ref[:n].detach().to(z2.dtype)) ** 2).mean()


def _view2_batch(batch, n):
    """The first n samples, images replaced by view 2 (AUGUR_INVAR_VIEW), everything else unchanged."""
    b = batch["observation.state"].shape[0]
    b2 = {k: (v[:n] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == b else v) for k, v in batch.items()}
    for k in list(b2.keys()):
        v = b2[k]
        if k.startswith("observation.images.") and not k.endswith("_padding_mask") and torch.is_tensor(v) and v.ndim in (4, 5):
            shape = v.shape
            x = v.reshape(-1, *shape[-3:]).float()
            x = _randconv(x) if INVAR_VIEW == "randconv" else _jitter(x, INVAR_JITTER)
            b2[k] = x.reshape(shape).to(v.dtype)
    return b2


def _action_dim(policy):
    try:
        return int(policy.config.output_features["action"].shape[0])
    except Exception:  # noqa: BLE001
        return 7


def view2_losses(policy, batch, z_ref, twopath=False):
    """LOG-059. One full forward pass of the first INVAR_FRAC of the batch on view 2, with the noisy actions,
    flow time and keep mask of the training pass. Returns
      C line (twopath False): (MSE(z_hat(view 2), sg z_hat), MSE(v(view 2), sg v))
      D line (twopath True):  (||P (z_hat(view 2) - sg z_hat)||^2 / k, MSE(v(view 2 | sg z_hat), sg v))
    where v is the predicted flow velocity over the real action dimensions."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    fs, m = _FS["fs"], policy.model
    b = batch["observation.state"].shape[0]
    n = max(1, int(round(b * INVAR_FRAC)))
    acts, noise, time_ = fs._fm
    v1, keep, last = fs.last_v, fs._keep, fs.last_pred
    b2 = _view2_batch(batch, n)
    images, img_masks = policy.prepare_images(b2)
    state = policy.prepare_state(b2)
    fs._force_keep = None if keep is None else keep[:n]
    fs._zcond = z_ref[:n].detach() if twopath else None
    try:
        m.forward(images, img_masks, b2[OBS_LANGUAGE_TOKENS], b2[OBS_LANGUAGE_ATTENTION_MASK], state,
                  acts[:n], noise[:n], time_[:n])
        z2, v2 = fs.last_pred, fs.last_v
    finally:
        fs._force_keep, fs._zcond = None, None
        fs.last_v, fs._keep, fs.last_pred = v1, keep, last
    ad = _action_dim(policy)
    la = ((v2[..., :ad] - v1[:n, :, :ad].detach()) ** 2).mean()
    dz = (z2 - z_ref[:n].detach().to(z2.dtype)).float()
    if not twopath:
        return (dz ** 2).mean(), la
    P = _FS["P"]
    lz = ((dz.flatten(1) @ P.T) ** 2).sum(1).mean() / P.shape[0]
    return lz, la


def load_basis(spec, dim, dev):
    """k x D orthonormal rows: a .npy file (S_k), or random:<k>:<seed> (the equal-size control)."""
    if spec.startswith("random:"):
        _, k, seed = spec.split(":")
        g = torch.Generator().manual_seed(int(seed))
        q = torch.linalg.qr(torch.randn(dim, int(k), generator=g))[0]
        P = q.T.contiguous()
    else:
        P = torch.as_tensor(np.load(spec), dtype=torch.float32)
    assert P.shape[1] == dim, f"basis has D={P.shape[1]}, the imagination has {dim}"
    assert torch.allclose(P @ P.T, torch.eye(P.shape[0]), atol=1e-3), "basis rows are not orthonormal"
    return P.to(dev)


def phase_of_rows(n_rows):
    """Episode phase of every LIBERO dataset row: (row - episode start) / (episode length - 1)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    e = LeRobotDatasetMetadata("lerobot/libero").episodes
    fr, to = np.asarray(e["dataset_from_index"]), np.asarray(e["dataset_to_index"])
    ph = np.zeros(int(to.max()), dtype=np.float32)
    for a, z in zip(fr, to):
        ph[a:z] = np.arange(z - a) / max(1, z - a - 1)
    assert len(ph) == n_rows, f"phase rows {len(ph)} != cache rows {n_rows}"
    return ph


def progress_loss(fs, index, tgt, z_hat, valid):
    """Direction B: the progress head reads the true future (trains the head) and the imagination
    (makes the imagination carry progress); both target the phase of the 1 s future frame."""
    rd = _FS["reader"]
    rows = index.detach().cpu().long().numpy().reshape(-1)
    ph = torch.from_numpy(rd["phase"][rd["fut"][rows]]).to(z_hat.device)
    v = valid.float()
    e_true = (fs.progress(tgt.detach()) - ph) ** 2
    e_imag = (fs.progress(z_hat) - ph) ** 2
    return ((e_true + e_imag) * v).sum() / v.sum().clamp(min=1.0)


def _randconv(x):
    """Random convolution per image (RandConv): random k x k filter mapping 3 -> 3 channels,
    weights ~ N(0, 1/(3 k^2)), output min-max rescaled per image, then mixed with the input by
    alpha ~ U(0, 1). x: (N, 3, H, W) in [0, 1]."""
    import torch.nn.functional as F

    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        k = int(torch.randint(0, 4, (1,))) * 2 + 1
        w = torch.randn(3, 3, k, k, device=x.device) * (1.0 / (3 * k * k)) ** 0.5
        y = F.conv2d(x[i:i + 1], w, padding=k // 2)
        lo, hi = y.amin(), y.amax()
        y = (y - lo) / (hi - lo + 1e-6)
        a = torch.rand(1, device=x.device)
        out[i] = (a * x[i:i + 1] + (1 - a) * y)[0]
    return out.clamp(0, 1)


def lora_drift(policy):
    """D = sum over LoRA projections of ||scale * B @ A||_F^2 (differentiable)."""
    tot = None
    for m in policy.modules():
        if isinstance(m, LoRALinear):
            t = ((m.scale * (m.lora_B @ m.lora_A)) ** 2).sum()
            tot = t if tot is None else tot + t
    return tot


def drift_from_file(path, scale):
    from safetensors.torch import load_file

    sd = load_file(path)
    tot = 0.0
    for k, a in sd.items():
        if k.startswith("online.") and k.endswith(".lora_A"):
            bmat = sd[k[:-len("lora_A")] + "lora_B"]
            tot += float(((scale * (bmat.float() @ a.float())) ** 2).sum())
    assert tot > 0, f"no online LoRA tensors in {path}"
    return tot


def remedy_info():
    return {"fs_detach": FS_DETACH, "drift_frac": DRIFT_FRAC, "drift_ref": DRIFT_REF or None,
            "drift_lambda": _FS.get("drift_lambda"), "invar_w": INVAR_W, "invar_frac": INVAR_FRAC if INVAR_W > 0 else None,
            "invar_view": INVAR_VIEW if INVAR_W > 0 else None, "gated": GATED,
            "cond_dropout": float(os.environ.get("AUGUR_COND_DROPOUT", "0")) or None,
            "horizon": HORIZON, "t0c_w": T0C_W or None, "pcgrad": PCGRAD, "lang_contrast": LANG_W or None,
            "actinv": ACTINV_W or None, "twopath": TWOPATH_W or None, "twopath_basis": TWOPATH_BASIS or None,
            "invar_detach": INVAR_DETACH, "prog": PROG_W > 0, "prog_w": PROG_W or None,
            "zpert_basis": os.environ.get("AUGUR_ZPERT_BASIS") or None,
            "zpert_size": float(os.environ.get("AUGUR_ZPERT_SIZE", "0")) or None,
            "lang_margin": LANG_MARGIN if LANG_W > 0 else None, "unc_w": UNC_W or None,
            "unc_tau": float(os.environ.get("AUGUR_UNC_TAU", "0.05")) if UNC_W > 0 else None,
            "mix_true": MIX_P or None}


def foresight_targets(index):
    """Dataset row indices (B,) -> (target (B, K, d) float32 on device, valid (B,) bool)."""
    fs, AF, rd, dev = _FS["fs"], _FS["AF"], _FS["reader"], _FS["dev"]
    rows = index.detach().cpu().long().numpy().reshape(-1)
    valid = torch.from_numpy(rd["valid"][rows]).to(dev)
    if FS_TARGET == "t3":
        emb = torch.from_numpy(np.array(rd["arr"][rd["fut"][rows]])).to(dev)
        tgt = AF.t3_target(_FS["policy_ref"], emb).float()
    elif FS_TARGET == "t2":
        tgt = AF.t2_target(torch.from_numpy(np.array(rd["arr"][rd["fut"][rows]])).to(dev))
    else:
        tgt = AF.standardise(fs, torch.from_numpy(np.array(rd["arr"][rows])).to(dev))
    return tgt, valid


def t0c_loss(policy, batch):
    """T0-C consistency: 1 - cos(prefix hidden states of a jittered view, stop-grad prefix hidden
    states of the training view), mean over valid prefix tokens, first INVAR_FRAC of the batch."""
    import lerobot.policies.smolvla.modeling_smolvla as M
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    b = batch["observation.state"].shape[0]
    n = max(1, int(round(b * INVAR_FRAC)))
    b1 = {k: (v[:n] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == b else v) for k, v in batch.items()}
    b2 = dict(b1)
    for k in list(b2.keys()):
        v = b2[k]
        if k.startswith("observation.images.") and not k.endswith("_padding_mask") and torch.is_tensor(v) and v.ndim in (4, 5):
            shape = v.shape
            x = v.reshape(-1, *shape[-3:]).float()
            x = _randconv(x) if INVAR_VIEW == "randconv" else _jitter(x, INVAR_JITTER)
            b2[k] = x.reshape(shape).to(v.dtype)
    m = policy.model

    def prefix_out(bb):
        images, img_masks = policy.prepare_images(bb)
        state = policy.prepare_state(bb)
        pe, pp, pa = m.embed_prefix(images, img_masks, bb[OBS_LANGUAGE_TOKENS], bb[OBS_LANGUAGE_ATTENTION_MASK], state=state)
        att2d = M.make_att_2d_masks(pp, pa)
        pos = torch.cumsum(pp, dim=1) - 1
        outs, _ = m.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                            inputs_embeds=[pe, None], use_cache=True)  # prefix-only: cache-filling path (see pretrain_foresight.py)
        return outs[0], pp

    with torch.no_grad():
        h1, pad = prefix_out(b1)
    h2, _ = prefix_out(b2)
    cos = torch.nn.functional.cosine_similarity(h2.float(), h1.float().detach(), dim=-1)
    w = pad.float()
    return ((1 - cos) * w).sum() / w.sum().clamp(min=1.0)


def setup_t0c(policy):
    inner = policy.forward

    def forward_with_t0c(batch, *a, **k):
        loss, d = inner(batch, *a, **k)
        if not policy.training:
            return loss, d
        c = t0c_loss(policy, batch)
        d["t0c_loss"] = float(c.detach())
        return loss + 0.1 * T0C_W * c, d

    policy.forward = forward_with_t0c
    msg = f"[augur] T0-C consistency loss, weight {T0C_W} x 0.1, view {INVAR_VIEW}, {INVAR_FRAC:.0%} of the batch"
    print(msg, flush=True)
    logging.info(msg)


def setup_drift(policy):
    assert DRIFT_REF, "AUGUR_DRIFT needs AUGUR_DRIFT_REF"
    d_ref = drift_from_file(DRIFT_REF, LORA_ALPHA / LORA_R)
    lam = DRIFT_FRAC * DRIFT_LREF / d_ref
    _FS["drift_lambda"], _FS["drift_ref_value"] = lam, d_ref
    inner = policy.forward

    def forward_with_drift(*a, **k):
        loss, d = inner(*a, **k)
        if not policy.training:
            return loss, d
        dr = lora_drift(policy)
        d["drift"] = float(dr)
        return loss + lam * dr, d

    policy.forward = forward_with_drift
    msg = f"[augur] remedy: drift penalty lambda_d={lam:.3e} (frac {DRIFT_FRAC}, D_ref {d_ref:.4g}, L_ref {DRIFT_LREF})"
    print(msg, flush=True)
    logging.info(msg)


# ----------------------------------------------------------------------------- hooks
import lerobot.scripts.lerobot_train as T  # noqa: E402

_make_policy = T.make_policy
_update_policy = T.update_policy


def make_policy_with_lora(*args, **kwargs):
    policy = _make_policy(*args, **kwargs)
    n = inject_lora(policy)
    policy._save_pretrained = _save_merged.__get__(policy)
    if FS_TARGET != "none":
        fs, msg = setup_foresight(policy)
        _FS["policy_ref"] = policy
        n_fs = sum(p.numel() for p in fs.parameters())
        print(f"[augur] foresight {FS_TARGET}-{FS_MODE} K={FS_K} lambda={FS_LAMBDA} ({n_fs:,} params); {msg}", flush=True)
        logging.info(f"[augur] foresight {FS_TARGET}-{FS_MODE} K={FS_K} lambda={FS_LAMBDA}; {msg}")
    if DRIFT_FRAC > 0:
        setup_drift(policy)
    if T0C_W > 0:
        setup_t0c(policy)
    n_lora = sum(p.numel() for name, p in policy.named_parameters() if "lora_" in name)
    logging.info(f"[augur] LoRA r={LORA_R} alpha={LORA_ALPHA} on {n} VLM projections ({n_lora:,} params); aug={AUG_NAME}")
    print(f"[augur] LoRA r={LORA_R} alpha={LORA_ALPHA} on {n} VLM projections ({n_lora:,} params); aug={AUG_NAME}", flush=True)
    return policy


_EMPTY_EVERY = int(os.environ.get("AUGUR_EMPTY_CACHE", "500"))
_STEP = [0]


def update_policy_with_aug(train_metrics, policy, batch, *args, **kwargs):
    out = _update_policy(train_metrics, policy, augment_batch(batch), *args, **kwargs)
    if FS_TARGET == "t3":
        _FS["fs"].ema_update(_FS["policy_ref"].model)
    _STEP[0] += 1
    if _EMPTY_EVERY and _STEP[0] % _EMPTY_EVERY == 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()  # LOG-007: release fragmented cached blocks
    return out


class _KeepIndex:
    """Wraps LeRobot's preprocessor so each sample's dataset row index survives as augur_index."""

    def __init__(self, pre):
        self._pre = pre

    def __call__(self, batch, *a, **k):
        idx = batch.get("index") if isinstance(batch, dict) else None
        out = self._pre(batch, *a, **k)
        if idx is not None and isinstance(out, dict):
            out["augur_index"] = idx
        return out

    def __getattr__(self, name):
        return getattr(self._pre, name)


_make_pre_post = T.make_pre_post_processors


def make_pre_post_keep_index(*args, **kwargs):
    pre, post = _make_pre_post(*args, **kwargs)
    return (_KeepIndex(pre) if FS_TARGET != "none" else pre), post


T.make_pre_post_processors = make_pre_post_keep_index


T.make_policy = make_policy_with_lora

# LeRobot's --policy.use_amp uses torch's default CUDA autocast dtype (float16). The registered
# precision is bfloat16 (LOG-002, LOG-004), so set the default before LeRobot reads it.
import torch as _torch  # noqa: E402

_AMP = {"bf16": _torch.bfloat16, "fp16": _torch.float16}[os.environ.get("AUGUR_AMP_DTYPE", "bf16")]
if _torch.cuda.is_available():
    _torch.set_autocast_dtype("cuda", _AMP)

T.update_policy = update_policy_with_aug

if __name__ == "__main__":
    T.main()
