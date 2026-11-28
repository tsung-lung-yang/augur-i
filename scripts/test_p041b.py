"""Tests for the LOG-010 analysis code, CPU only. Run in the `augur` env (safe while the GPU trains):
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python scripts/test_p041b.py
Part A (torch only):
  1. fs_log.Logger assigns the error of call c to the target seen at call c + H / n (H = 10 steps),
     leaves the last calls NaN, and writes the chunk file.
  2. fs_targets.EmaMerged turns merged online-LoRA weights into W0 + s B_ema A_ema and restores them.
Part B (needs LeRobot; random SmolVLA as in test_remedies.py):
  3. ZHAT_HOOK returning z_hat unchanged leaves sample_actions identical (logging cannot change
     actions); replacing z_hat changes TT actions but not TR actions; AUGUR_TT_OFF changes TT actions.
  4. t3 target of a merged checkpoint with EmaMerged equals the training-time t3 target (unmerged
     LoRA with the EMA swap).
  5. offline_common.prefix_features runs on a plain and on a TT policy (prefix-only pass) and, with
     the same weights, gives the same features (the foresight queries are excluded); actions() runs.
"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
ok = True


def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}", flush=True)
    ok &= bool(cond)


import augur_foresight as AF  # noqa: E402
import fs_log  # noqa: E402
import fs_targets  # noqa: E402

tmp = tempfile.mkdtemp(prefix="augur_p041b_test_")

# ---------------------------------------------------------------- 1
print("=== 1. logger alignment", flush=True)
B, K, D, C = 3, 4, 8, 7
targets = [torch.randn(B, K, D) for _ in range(C)]


class FakeTargets:
    def __init__(self, *a, **k):
        self.target = "t3"
        self.i = 0

    def frame_target(self, main):  # the frame of call c carries c in its first pixel
        return targets[int(main[0, 0, 0, 0])]


fs_targets_orig = fs_log.fs_targets.Targets
fs_log.fs_targets.Targets = FakeTargets
pol = types.SimpleNamespace(config=types.SimpleNamespace(n_action_steps=5))
L = fs_log.Logger(pol, None, os.path.join(tmp, "log"), {})
fs_log.fs_targets.Targets = fs_targets_orig
check("horizon in calls = 2", L.h == 2)
for c in range(C):
    imgs = [torch.full((B, 3, 8, 8), float(c))]
    # the prediction of call c equals the target seen at call c + 2 for slot 0, its negative for slot 1
    z = targets[c + 2].clone() if c + 2 < C else torch.randn(B, K, D)
    if c + 2 < C:
        z[1] = -targets[c + 2][1]
    out = L.hook(z, imgs)
    check(f"hook returns z unchanged (call {c})", torch.equal(out, z)) if c == 0 else None
done = np.zeros((B, 40), bool)
done[:, 30:] = True
L.flush(5, {"done": torch.from_numpy(done)})
d = dict(np.load(os.path.join(tmp, "log", "c0005.npz")))
check("aligned error 0 where prediction = future target", np.allclose(d["err"][: C - 2, 0], 0, atol=1e-6))
check("aligned error 2 where prediction = -target", np.allclose(d["err"][: C - 2, 1], 2, atol=1e-6))
check("last H/n calls NaN", np.isnan(d["err"][C - 2:]).all())
check("steps = call x n_action_steps", list(d["step"]) == [0, 5, 10, 15, 20, 25, 30])
check("done saved", d["done"].shape == (B, 40))

# ---------------------------------------------------------------- 2
print("\n=== 2. EmaMerged", flush=True)
from safetensors.torch import save_file  # noqa: E402

vwe = nn.Module()
vwe.layer = nn.Module()
vwe.layer.q_proj = nn.Linear(6, 5, bias=False)
W0 = torch.randn(5, 6)
r, alpha = 2, 4
s = alpha / r
A_on, B_on, A_em, B_em = torch.randn(r, 6), torch.randn(5, r), torch.randn(r, 6), torch.randn(5, r)
vwe.layer.q_proj.weight.data = W0 + s * B_on @ A_on
ck = Path(tmp) / "ck"
ck.mkdir()
json.dump({"lora_r": r, "lora_alpha": alpha}, open(ck / "augur_train.json", "w"))
save_file({"online.layer.q_proj.lora_A": A_on, "online.layer.q_proj.lora_B": B_on,
           "ema.layer.q_proj.lora_A": A_em, "ema.layer.q_proj.lora_B": B_em}, str(ck / "augur_lora.safetensors"))
fake = types.SimpleNamespace(model=types.SimpleNamespace(vlm_with_expert=vwe))
em = fs_targets.EmaMerged(fake, ck)
with em():
    check("inside: W0 + s B_ema A_ema", torch.allclose(vwe.layer.q_proj.weight, W0 + s * B_em @ A_em, atol=1e-5))
check("restored after", torch.allclose(vwe.layer.q_proj.weight, W0 + s * B_on @ A_on, atol=1e-6))

# ---------------------------------------------------------------- Part B
try:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
except ImportError:
    print("\nLeRobot not available: part B skipped")
    print("\nALL OK (part A only)" if ok else "\nSOME TESTS FAILED", flush=True)
    sys.exit(0 if ok else 1)

import copy  # noqa: E402

import train_augur as TA  # noqa: E402

cfg = SmolVLAConfig(load_vlm_weights=False, device="cpu")
cfg.input_features = {
    "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
base = SmolVLAPolicy(cfg)
TA.inject_lora(base)
with torch.no_grad():
    for n, p_ in base.named_parameters():
        if ".lora_B" in n:
            p_.add_(torch.randn_like(p_) * 0.01)
g = torch.Generator().manual_seed(1)
b = 2
batch = {
    "observation.images.image": torch.rand(b, 3, 256, 256, generator=g),
    "observation.images.image2": torch.rand(b, 3, 256, 256, generator=g),
    "observation.state": torch.randn(b, 8, generator=g),
    "observation.language.tokens": torch.randint(0, 1000, (b, 12), generator=g),
    "observation.language.attention_mask": torch.ones(b, 12, dtype=torch.bool),
}
noise = torch.randn(b, cfg.chunk_size, cfg.max_action_dim, generator=g)


def acts(pol):
    m = pol.model
    images, img_masks = pol.prepare_images(batch)
    state = pol.prepare_state(batch)
    with torch.no_grad():
        return m.sample_actions(images, img_masks, batch["observation.language.tokens"],
                                batch["observation.language.attention_mask"], state, noise=noise.clone())


print("\n=== 3. ZHAT_HOOK and TT_OFF in sample_actions", flush=True)
for mode in ("tt", "tr"):
    torch.manual_seed(123)
    pol = copy.deepcopy(base)
    fs = AF.install(pol, "t3", mode, k=4)
    with torch.no_grad():
        fs.head[-1].weight.mul_(50)  # an imagination large enough to matter
    pol.eval()
    a0 = acts(pol)
    AF.ZHAT_HOOK = lambda z, im: z
    a1 = acts(pol)
    AF.ZHAT_HOOK = lambda z, im: torch.zeros_like(z)
    a2 = acts(pol)
    AF.ZHAT_HOOK = None
    check(f"{mode}: identity hook leaves actions unchanged", torch.equal(a0, a1))
    if mode == "tt":
        check("tt: replacing z_hat changes actions", float((a0 - a2).abs().max()) > 1e-4, f"{float((a0 - a2).abs().max()):.2e}")
        AF.TT_OFF = True
        a3 = acts(pol)
        AF.TT_OFF = False
        check("tt: TT_OFF changes actions", float((a0 - a3).abs().max()) > 1e-4)
    else:
        check("tr: replacing z_hat does not change actions", torch.equal(a0, a2))

print("\n=== 4. t3 target: merged checkpoint + EmaMerged = training-time target", flush=True)
TA._FS.clear()
TA.FS_TARGET, TA.FS_MODE, TA.FS_K, TA.FS_LAMBDA, TA.FS_INIT = "t3", "tt", 4, 0.1, ""
cache = os.path.join(tmp, "cache")
os.makedirs(cache)
N = 40
np.save(f"{cache}/libero_future.npy", np.minimum(np.arange(N) + 10, N - 1))
np.save(f"{cache}/libero_valid.npy", np.arange(N) + 10 < N)
np.save(f"{cache}/libero_emb.npy", np.random.default_rng(0).normal(0, 1, (N, 64, 960)).astype(np.float16))
TA.FS_CACHE = cache
torch.manual_seed(5)
pol = copy.deepcopy(base)
pol._save_pretrained = TA._save_merged.__get__(pol)
fs, _ = TA.setup_foresight(pol)
TA._FS["policy_ref"] = pol
with torch.no_grad():  # EMA != online, so the swap matters
    for k_ in fs.ema:
        fs.ema[k_] = fs.ema[k_] + torch.randn_like(fs.ema[k_]) * 0.02
emb = torch.randn(2, 64, 960)
ref = AF.t3_target(pol, emb).float()
online = None
with torch.no_grad():
    saved = fs.ema
    fs.ema = {n: p_.detach().clone() for n, p_ in fs.lora_params(pol.model).items()}
    online = AF.t3_target(pol, emb).float()
    fs.ema = saved
out = Path(tmp) / "merged"
out.mkdir()
pol.eval()
pol._save_pretrained(out)
pol2 = SmolVLAPolicy.from_pretrained(str(out))
AF.load_for_eval(pol2, str(out))
with fs_targets.EmaMerged(pol2, str(out))():
    got = AF.t3_target(pol2, emb).float()
plain = AF.t3_target(pol2, emb).float()
e_ref = float((got - ref).norm() / ref.norm())
e_plain = float((plain - ref).norm() / ref.norm())
e_on = float((plain - online).norm() / online.norm())
check("merged + EmaMerged equals the EMA target", e_ref < 2e-2 and e_ref < 0.5 * e_plain,
      f"rel diff {e_ref:.1e} (without the swap {e_plain:.1e})")
check("merged without swap equals the online target", e_on < 2e-2, f"rel diff {e_on:.1e}")

print("\n=== 5. offline_common prefix features and actions", flush=True)
import offline_common as O  # noqa: E402

plain = copy.deepcopy(base).eval()
torch.manual_seed(123)
ttp = copy.deepcopy(base)
AF.install(ttp, "t3", "tt", k=4)
ttp.eval()
f_plain = O.prefix_features(plain, batch)
f_tt = O.prefix_features(ttp, batch)
check("prefix features: shape and finite", f_plain.shape[0] == b and bool(torch.isfinite(f_plain).all()), str(tuple(f_plain.shape)))
rel = float((f_tt - f_plain).norm() / f_plain.norm())
check("queries excluded: TT policy features equal the plain policy's", rel < 1e-3, f"rel diff {rel:.1e}")
a = O.actions(ttp, batch, noise)
check("actions(): (B, chunk, 7) finite", a.shape == (b, cfg.chunk_size, 7) and bool(torch.isfinite(a).all()), str(tuple(a.shape)))

print("\nALL OK" if ok else "\nSOME TESTS FAILED", flush=True)
sys.exit(0 if ok else 1)
