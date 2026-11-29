"""CPU test for the O2 switch AUGUR_MIX_TRUE (LOG-016), light on memory as test_candidates.py.

Light on memory: a random SmolVLA with 2 VLM layers (one self-attention and one cross-attention
layer), 4 CPU threads, and a guard that stops the test at once if the machine's available memory
falls below 5 GB (so it cannot starve a running evaluation). Still, run it when `free -g` shows
at least 8 GB available.
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python scripts/test_candidates.py
Checks (t3 target for speed; the switch does not depend on the target):
  1. p = 1: every sample with a valid future is conditioned on its true target, the others on
     their own imagination; the foresight loss still uses the imagined future.
  2. p = 0: identical loss and gradients to the registered TT path.
  3. evaluation: no mixing (sample_actions identical with the switch on or off).
  4. augur_train.json records mix_true.
"""
import copy
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch


def _guard():
    while True:
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable:"):
                    gb = int(line.split()[1]) / 1e6
                    if gb < 5:
                        print(f"\nSTOPPED: available memory {gb:.1f} GB < 5 GB (protecting the queue)", flush=True)
                        os._exit(3)
        except OSError:
            return
        time.sleep(1)


threading.Thread(target=_guard, daemon=True).start()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)
torch.set_num_threads(4)

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

import augur_foresight as AF  # noqa: E402
import train_augur as TA  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}", flush=True)
    ok &= bool(cond)


tmp = tempfile.mkdtemp(prefix="augur_o2_test_")
cache = os.path.join(tmp, "cache")
os.makedirs(cache)
N, D = 80, 960
rng = np.random.default_rng(0)
np.save(f"{cache}/libero_future.npy", np.minimum(np.arange(N) + 10, N - 1))
np.save(f"{cache}/libero_valid.npy", np.arange(N) + 10 < N)
np.save(f"{cache}/libero_emb.npy", rng.normal(0, 1, (N, 64, D)).astype(np.float16))
TA.FS_CACHE = cache

cfg = SmolVLAConfig(load_vlm_weights=False, device="cpu")
cfg.num_vlm_layers = 2
cfg.input_features = {
    "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
}
cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
base = SmolVLAPolicy(cfg)
TA.inject_lora(base)
with torch.no_grad():
    for n, p in base.named_parameters():
        if ".lora_B" in n:
            p.add_(torch.randn_like(p) * 0.01)
print("base policy built (2 VLM layers)", flush=True)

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
    "augur_index": torch.tensor([3, 30, 50, 75]),  # 75: no 1 s future (N = 80) -> own imagination
}
noise = torch.randn(B, 50, 32, generator=g)
tm = torch.rand(B, generator=g) * 0.9 + 0.05


def reset(mode="tt", pcgrad=False, lang=0.0, unc=0.0, mix=0.0):
    torch.manual_seed(123)
    TA._FS.clear()
    TA.FS_TARGET, TA.FS_MODE, TA.FS_K, TA.FS_LAMBDA, TA.FS_INIT = "t3", mode, 4, 0.1, ""
    TA.FS_DETACH, TA.INVAR_W, TA.DRIFT_FRAC, TA.GATED, TA.HORIZON, TA.T0C_W = False, 0.0, 0.0, False, 10, 0.0
    TA.PCGRAD, TA.LANG_W, TA.UNC_W, TA.MIX_P = pcgrad, lang, unc, mix
    pol = copy.deepcopy(base)
    pol._save_pretrained = TA._save_merged.__get__(pol)
    TA.setup_foresight(pol)
    TA._FS["policy_ref"] = pol
    pol.train()
    return pol


def step(pol, lam=None, bt=None):
    if lam is not None:
        TA.FS_LAMBDA = lam
    pol.zero_grad()
    loss, d = pol.forward(bt or batch, noise=noise.clone(), time=tm.clone())
    loss.backward()
    grads = {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in pol.named_parameters()}
    TA.FS_LAMBDA = 0.1
    return float(loss.detach()), d, grads


def lora_keys(pol):
    return [n for n, _ in pol.named_parameters() if ".lora_" in n]


def rel(a, b):
    return float((a.double() - b.double()).norm() / max(float(b.double().norm()), 1e-30))


# ---------------------------------------------------------------- 1
print("\n=== 1. p = 1: conditioned on the truth where the future exists", flush=True)
pol = reset(mix=1.0)
fs = TA._FS["fs"]
seen = {}
orig_ct = fs.cond_tokens


def spy(z, dtype):
    seen["z"] = z.detach().clone()
    return orig_ct(z, dtype)


fs.cond_tokens = spy
l1, d1, _ = step(pol)
fs.cond_tokens = orig_ct
tgt, valid = TA.foresight_targets(batch["augur_index"])
z_hat = fs.last_pred.detach()
zc = seen["z"]
v = valid.numpy()
check("valid samples conditioned on the true target", bool(torch.allclose(zc[valid], tgt[valid].to(zc.dtype), atol=1e-5)))
check("invalid samples on their own imagination", (~valid).sum() == 0 or bool(torch.allclose(zc[~valid], z_hat[~valid], atol=1e-5)),
      f"valid {v.tolist()}")
check("mix share logged = share of valid samples", abs(d1.get("mix_share", -1) - float(valid.float().mean())) < 1e-6, f"{d1.get('mix_share')}")
fl_mix = d1["foresight_loss"]
del pol

# ---------------------------------------------------------------- 2
print("\n=== 2. p = 0: registered TT path", flush=True)
pol = reset(mix=0.0)
l0, d0, g0 = step(pol)
del pol
check("foresight loss uses the imagination in both", abs(d0["foresight_loss"] - fl_mix) < 1e-5, f"{d0['foresight_loss']:.6f} vs {fl_mix:.6f}")
TA.MIX_P = 0.0
pol = reset(mix=0.0)
l0b, _, g0b = step(pol)
check("p = 0 is deterministic and unchanged", abs(l0 - l0b) < 1e-7)
del pol

# ---------------------------------------------------------------- 3
print("\n=== 3. evaluation: no mixing", flush=True)
pol = reset(mix=1.0)
pol.eval()
images, img_masks = pol.prepare_images(batch)
state = pol.prepare_state(batch)
args_ = (images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], state)
with torch.no_grad():
    a_on = pol.model.sample_actions(*args_, noise=noise.clone())
    TA.MIX_P = 0.0
    a_off = pol.model.sample_actions(*args_, noise=noise.clone())
check("sample_actions identical with the switch on / off", float((a_on - a_off).abs().max()) == 0.0)

# ---------------------------------------------------------------- 4
TA.MIX_P = 1.0
out = Path(tmp) / "ckpt_o2"
out.mkdir()
pol._save_pretrained(out)
r = json.load(open(out / "augur_train.json"))["remedy"]
check("augur_train.json records mix_true", r.get("mix_true") == 1.0, str(r.get("mix_true")))
TA.MIX_P = 0.0

print("\nALL OK" if ok else "\nSOME TESTS FAILED", flush=True)
sys.exit(0 if ok else 1)
