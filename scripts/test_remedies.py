"""Tests for the C-line round-1 remedy switches in train_augur.py (LOG-008), CPU only.

Run in the `augur` env (does not touch the GPU, safe while training runs):
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python scripts/test_remedies.py
Uses a randomly initialised SmolVLA and a small fake target cache, like test_finetune_foresight.py.
Checks:
  1. AUGUR_FS_DETACH (t3-TR and t5-TT): LoRA gradients equal those of the action loss alone, while
     queries / head (and TT conditioning) still receive foresight gradients; the loss value is
     unchanged by the switch.
  2. AUGUR_INVAR (t3-TR): the loss grows by lambda * w * the logged invariance loss; the invariance
     term sends gradients to LoRA and queries.
  3. AUGUR_DRIFT (T0 and t3-TR): lambda_d is calibrated so that at the reference drift the penalty
     equals frac * L_ref; the loss grows by lambda_d * D; gradients flow to lora_A / lora_B.
  4. defaults off: with no switch the loss and gradients equal the registered implementation.
  5. augur_train.json records the remedy settings.
"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import augur_foresight as AF  # noqa: E402
import train_augur as TA  # noqa: E402

tmp = tempfile.mkdtemp(prefix="augur_remedy_test_")
cache = os.path.join(tmp, "cache")
os.makedirs(cache)
N, D = 120, 960
rng = np.random.default_rng(0)
np.save(f"{cache}/libero_future.npy", np.minimum(np.arange(N) + 10, N - 1))
np.save(f"{cache}/libero_valid.npy", np.arange(N) + 10 < N)
np.save(f"{cache}/libero_emb.npy", rng.normal(0, 1, (N, 64, D)).astype(np.float16))
np.save(f"{cache}/libero_flow.npy", rng.normal(0, 0.02, (N, 4, 32)).astype(np.float16))
np.save(f"{cache}/libero_dino.npy", rng.normal(0, 1, (N, 4, 768)).astype(np.float16))
json.dump({"libero": {"mean": [0.001] * 32, "std": [0.02] * 32}, "ssv2": {"mean": [0.0] * 32, "std": [0.05] * 32}},
          open(f"{cache}/flow_stats.json", "w"))
TA.FS_CACHE = cache

cfg = SmolVLAConfig(load_vlm_weights=False, device="cpu")
cfg.input_features = {
    "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
base = SmolVLAPolicy(cfg)
TA.inject_lora(base)
with torch.no_grad():  # a trained-looking LoRA (B = 0 at init would make drift and its gradient trivial)
    for n, p in base.named_parameters():
        if ".lora_B" in n:
            p.add_(torch.randn_like(p) * 0.01)
print("base policy built", flush=True)

B = 4
g = torch.Generator().manual_seed(1)
batch = {
    "observation.images.image": torch.rand(B, 3, 256, 256, generator=g),
    "observation.images.image2": torch.rand(B, 3, 256, 256, generator=g),
    "observation.state": torch.randn(B, 8, generator=g),
    "observation.language.tokens": torch.randint(0, 1000, (B, 12), generator=g),
    "observation.language.attention_mask": torch.ones(B, 12, dtype=torch.bool),
    "action": torch.randn(B, 50, 7, generator=g),
    "action_is_pad": torch.zeros(B, 50, dtype=torch.bool),
    "augur_index": torch.tensor([3, 50, 70, N - 2]),
}
noise = torch.randn(B, 50, 32, generator=g)
tm = torch.rand(B, generator=g) * 0.9 + 0.05
ok = True


def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}", flush=True)
    ok &= bool(cond)


def reset(target="none", mode="tr", detach=False, invar=0.0, drift=0.0, drift_ref=""):
    torch.manual_seed(123)  # identical foresight initialisation (queries, head) in every compared policy
    TA._FS.clear()
    TA.FS_TARGET, TA.FS_MODE, TA.FS_K, TA.FS_LAMBDA, TA.FS_INIT = target, mode, 4, 0.1, ""
    TA.FS_DETACH, TA.INVAR_W, TA.DRIFT_FRAC, TA.DRIFT_REF = detach, invar, drift, drift_ref
    pol = copy.deepcopy(base)
    pol._save_pretrained = TA._save_merged.__get__(pol)
    if target != "none":
        fs, msg = TA.setup_foresight(pol)
        TA._FS["policy_ref"] = pol
        print("  ", msg, flush=True)
    if drift > 0:
        TA.setup_drift(pol)
    pol.train()
    return pol


def step(pol, lam=None):
    if lam is not None:
        TA.FS_LAMBDA = lam
    pol.zero_grad()
    loss, d = pol.forward(batch, noise=noise.clone(), time=tm.clone())
    loss.backward()
    grads = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in pol.named_parameters()}
    TA.FS_LAMBDA = 0.1
    return float(loss.detach()), d, grads


def norm(g, keys):
    return float(sum(float((g[k].double() ** 2).sum()) for k in keys if g[k] is not None)) ** 0.5


def diff(a, b, keys):
    return float(sum(float(((a[k].double() - b[k].double()) ** 2).sum()) for k in keys
                     if a[k] is not None and b[k] is not None)) ** 0.5


def same(a, b, keys, tol=1e-5):
    """Global relative difference ||a - b|| / ||b|| over the listed parameters."""
    if any((a[k] is None) != (b[k] is None) for k in keys):
        return False, float("inf")
    r = diff(a, b, keys) / max(norm(b, keys), 1e-30)
    return r < tol, r


def lora_keys(pol):
    return [n for n, _ in pol.named_parameters() if ".lora_" in n]


# ---------------------------------------------------------------------------- 1 and 4
for target, mode in (("t3", "tr"), ("t5", "tt")):
    print(f"\n=== detach: {target}-{mode}", flush=True)
    # lambda is raised to 100 here so that the foresight part of the LoRA gradient is far larger than
    # bf16 rounding in the VLM (at lambda 0.1 with an untrained head it is ~0.4% of the action part,
    # the same size as the rounding); the hook removes it linearly, so the check holds for any lambda
    LAM = 100.0
    pol = reset(target, mode)
    l_act, _, g_act = step(pol, lam=0.0)          # action loss only
    l_reg, _, g_reg = step(pol, lam=LAM)          # registered implementation
    pol = reset(target, mode, detach=True)
    l_det, d_det, g_det = step(pol, lam=LAM)
    lk = lora_keys(pol)
    # share of the foresight gradient on LoRA that remains after detaching (bf16 VLM: rounding only)
    removed = diff(g_reg, g_act, lk)
    left = diff(g_det, g_act, lk) / max(removed, 1e-30)
    check("(control) registered LoRA grads include foresight", removed > 1e-3 * norm(g_act, lk),
          f"||foresight part|| / ||action part|| = {removed / max(norm(g_act, lk), 1e-30):.2e}")
    check("LoRA grads = action-loss grads (foresight part removed)", left < 1e-2, f"remaining share {left:.1e}")
    check("loss value unchanged by detach", abs(l_det - l_reg) < 1e-5, f"{l_det:.6f} vs {l_reg:.6f}")
    fk = [n for n in g_det if ".augur." in n and ("queries" in n or "head" in n)]
    eqf, _ = same(g_det, g_reg, fk, tol=1e-4)
    check("queries / head grads unchanged", eqf and all(g_det[k] is not None and g_det[k].abs().sum() > 0 for k in fk))
    if mode == "tt":
        ck = [n for n in g_det if "cond_proj" in n]
        check("TT conditioning still learns", all(g_det[k] is not None and g_det[k].abs().sum() > 0 for k in ck))
    nl = [n for n in g_det if ".lora_" not in n and ".augur." not in n and g_det[n] is not None]
    eqo, w3 = same(g_det, g_reg, nl, tol=1e-4)
    check("action expert grads unchanged", eqo, f"rel diff {w3:.1e}")

# ---------------------------------------------------------------------------- 2
print("\n=== invariance: t3-tr", flush=True)
pol = reset("t3", "tr")
l_reg, _, g_reg = step(pol)
pol = reset("t3", "tr", invar=1.0)
l_inv, d_inv, g_inv = step(pol)
inv = d_inv.get("invar_loss", float("nan"))
check("invariance loss logged and > 0", inv > 0, f"{inv:.5f}")
check("loss = registered + lambda * w * invariance", abs((l_inv - l_reg) - 0.1 * 1.0 * inv) < 1e-4,
      f"diff {l_inv - l_reg:.6f} vs {0.1 * inv:.6f}")
neq, w = same(g_inv, g_reg, lora_keys(pol), tol=1e-6)
check("invariance changes LoRA grads", not neq, f"rel diff {w:.1e}")
qk = [n for n in g_inv if n.endswith("augur.queries")]
neq, w = same(g_inv, g_reg, qk, tol=1e-6)
check("invariance changes query grads", not neq, f"rel diff {w:.1e}")

print("\n=== invariance, randconv view: t3-tr", flush=True)
TA.INVAR_VIEW = "randconv"
x = torch.rand(3, 3, 32, 32)
y = TA._randconv(x)
check("randconv keeps shape and range", y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1)
check("randconv changes the image", float((y - x).abs().mean()) > 1e-3)
pol = reset("t3", "tr", invar=1.0)
l_rc, d_rc, g_rc = step(pol)
inv = d_rc.get("invar_loss", float("nan"))
check("randconv invariance loss logged and > 0", inv > 0, f"{inv:.5f}")
check("loss = registered + lambda * w * invariance (randconv)", abs((l_rc - l_reg) - 0.1 * inv) < 1e-4,
      f"diff {l_rc - l_reg:.6f} vs {0.1 * inv:.6f}")
TA.INVAR_VIEW = "jitter"

# ---------------------------------------------------------------------------- 3
for target in ("none", "t3"):
    print(f"\n=== drift: {target}", flush=True)
    ref = os.path.join(tmp, f"ref_{target}.safetensors")
    with torch.no_grad():  # reference = this LoRA x 2, so D_ref = 4 D_now
        sd = {f"online.{n}": (p.detach().float() * (2.0 if n.endswith("lora_B") else 1.0))
              for n, p in base.named_parameters() if ".lora_" in n}
    save_file(sd, ref)
    pol = reset(target, "tr")
    l0, _, g0 = step(pol)
    pol = reset(target, "tr", drift=0.1, drift_ref=ref)
    l1, d1, g1 = step(pol)
    lam = TA._FS["drift_lambda"]
    dref = TA._FS["drift_ref_value"]
    dnow = float(TA.lora_drift(pol))
    check("D_ref = 4 x D_now (fake reference)", abs(dref / dnow - 4.0) < 1e-3, f"{dref:.4g} vs {dnow:.4g}")
    check("calibration: lambda_d * D_ref = frac * L_ref", abs(lam * dref - 0.1 * TA.DRIFT_LREF) < 1e-9)
    check("loss = base + lambda_d * D", abs((l1 - l0) - lam * dnow) < 1e-5, f"{l1 - l0:.6f} vs {lam * dnow:.6f}")
    check("drift logged", abs(d1.get("drift", -1) - dnow) < 1e-4 * dnow)
    neq, _ = same(g1, g0, lora_keys(pol), tol=1e-7)
    check("drift penalty changes LoRA grads", not neq)
    out = os.path.join(tmp, f"ckpt_drift_{target}")
    os.makedirs(out)
    pol.eval()
    pol._save_pretrained(Path(out))
    info = json.load(open(os.path.join(out, "augur_train.json")))
    r = info.get("remedy", {})
    check("augur_train.json records the remedy", r.get("drift_frac") == 0.1 and abs(r.get("drift_lambda", 0) - lam) < 1e-12, str(r))

TA.FS_DETACH, TA.INVAR_W, TA.DRIFT_FRAC = False, 0.0, 0.0
print("\nALL OK" if ok else "\nSOME TESTS FAILED", flush=True)
sys.exit(0 if ok else 1)
