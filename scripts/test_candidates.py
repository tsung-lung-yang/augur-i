"""CPU tests for the three unregistered candidates in train_augur.py / augur_foresight.py.

Light on memory: a random SmolVLA with 2 VLM layers (one self-attention and one cross-attention
layer), 4 CPU threads, and a guard that stops the test at once if the machine's available memory
falls below 5 GB (so it cannot starve a running evaluation). Still, run it when `free -g` shows
at least 8 GB available.
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python scripts/test_candidates.py
Checks:
  1. AUGUR_PCGRAD (t3-TR, lambda 100): each LoRA gradient equals the PCGrad projection computed by
     hand from the action-only and registered gradients; queries / head unchanged; loss unchanged.
     The detach remedy, which shares the hook, still gives the action-only LoRA gradient.
  2. AUGUR_LANG_CONTRAST (t3-TR): loss = registered + lambda * w * logged hinge; LoRA and queries
     receive its gradient; with identical instructions in the batch the term is 0.
  3. AUGUR_UNC (t3-TT): e_hat >= 0 and w in (0, 1) per sample; logged unc loss = mean (e_hat - err)^2;
     theta and the error head get gradients; with theta = 100 (w = 1) actions equal those of the
     same model without the weight; saved and reloaded with augur_train.json "unc".
  4. Defaults off: remedy_info() reports all three off.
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


tmp = tempfile.mkdtemp(prefix="augur_cand_test_")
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
    "augur_index": torch.tensor([3, 30, 50, 60]),
}
noise = torch.randn(B, 50, 32, generator=g)
tm = torch.rand(B, generator=g) * 0.9 + 0.05


def reset(mode="tr", pcgrad=False, lang=0.0, unc=0.0):
    torch.manual_seed(123)
    TA._FS.clear()
    TA.FS_TARGET, TA.FS_MODE, TA.FS_K, TA.FS_LAMBDA, TA.FS_INIT = "t3", mode, 4, 0.1, ""
    TA.FS_DETACH, TA.INVAR_W, TA.DRIFT_FRAC, TA.GATED, TA.HORIZON, TA.T0C_W = False, 0.0, 0.0, False, 10, 0.0
    TA.PCGRAD, TA.LANG_W, TA.UNC_W = pcgrad, lang, unc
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
print("\n=== 1. PCGrad: t3-tr", flush=True)
LAM = 100.0
pol = reset()
l_act, _, g_act = step(pol, lam=0.0)
l_reg, _, g_reg = step(pol, lam=LAM)
del pol
pol = reset(pcgrad=True)
l_pc, d_pc, g_pc = step(pol, lam=LAM)
_, d_pc2, _ = step(pol, lam=LAM)
n_conf, num, den, num0 = 0, 0.0, 0.0, 0.0
for k in lora_keys(pol):
    if g_reg[k] is None or g_act[k] is None:
        continue
    a, gf = g_act[k].double(), (g_reg[k] - g_act[k]).double()
    dot = float((gf * a).sum())
    exp = g_reg[k].double() - (min(dot, 0.0) / max(float((a * a).sum()), 1e-30)) * a
    n_conf += dot < 0
    num += float(((g_pc[k].double() - exp) ** 2).sum())
    num0 += float(((g_reg[k].double() - exp) ** 2).sum())
    den += float((exp ** 2).sum())
err, err0 = (num / den) ** 0.5, (num0 / den) ** 0.5
check("LoRA grads = hand-computed per-tensor projection", err < 2e-2 and err < 0.2 * err0,
      f"rel diff {err:.1e} (registered vs projection {err0:.1e}); {n_conf} conflicting tensors")
check("some tensors conflict (the test exercises the projection)", n_conf > 0)
check("loss unchanged", abs(l_pc - l_reg) < 1e-5)
qk = [k for k in g_pc if ".augur." in k and g_pc[k] is not None]
check("queries / head grads unchanged", max(rel(g_pc[k], g_reg[k]) for k in qk) < 1e-3)
check("conflict share logged", 0 <= d_pc2.get("pcgrad_conflict", -1) <= 1, f"{d_pc2.get('pcgrad_conflict')}")
del pol
TA._FS.clear()  # the detach remedy shares the hook: it must still give the action-only gradient
torch.manual_seed(123)
TA.FS_DETACH, TA.PCGRAD = True, False
pol = copy.deepcopy(base)
TA.setup_foresight(pol)
TA._FS["policy_ref"] = pol
pol.train()
_, _, g_det = step(pol, lam=LAM)
TA.FS_DETACH = False
lk = [k for k in lora_keys(pol) if g_det[k] is not None and g_act[k] is not None]
num = sum(float(((g_det[k] - g_act[k]).double() ** 2).sum()) for k in lk)
rem = sum(float(((g_reg[k] - g_act[k]).double() ** 2).sum()) for k in lk)
check("detach (shared hook) still gives the action-only LoRA gradient", (num / rem) ** 0.5 < 1e-2, f"remaining share {(num / rem) ** 0.5:.1e}")
del pol, g_act, g_reg, g_pc, g_det

# ---------------------------------------------------------------- 2
print("\n=== 2. language-contrastive foresight: t3-tr", flush=True)
pol = reset()
l_reg, _, g_reg = step(pol)
del pol
pol = reset(lang=1.0)
l_lc, d_lc, g_lc = step(pol)
lc = d_lc.get("lang_contrast", float("nan"))
check("hinge logged and >= 0", lc >= 0, f"{lc:.5f}")
check("loss = registered + lambda * w * hinge", abs((l_lc - l_reg) - 0.1 * lc) < 1e-4, f"{l_lc - l_reg:.6f} vs {0.1 * lc:.6f}")
lk = lora_keys(pol)
num = sum(float(((g_lc[k] - g_reg[k]).double() ** 2).sum()) for k in lk if g_lc[k] is not None and g_reg[k] is not None)
check("LoRA grads change", lc == 0 or num > 0)
q = [k for k in g_lc if k.endswith("augur.queries")][0]
check("query grads change", lc == 0 or rel(g_lc[q], g_reg[q]) > 1e-6)
same = dict(batch)
same["observation.language.tokens"] = batch["observation.language.tokens"][:1].repeat(B, 1)
_, d_same, _ = step(pol, bt=same)
check("identical instructions: term is 0", d_same.get("lang_contrast", -1) == 0.0, f"{d_same.get('lang_contrast')}")
del pol, g_reg, g_lc

# ---------------------------------------------------------------- 3
print("\n=== 3. uncertainty-gated imagination: t3-tt", flush=True)
pol = reset("tt", unc=1.0)
fs = TA._FS["fs"]
l_u, d_u, g_u = step(pol)
e, w = fs.last_ehat, fs._w
check("e_hat >= 0 and w in (0, 1), per sample", e.shape == (B,) and bool((e >= 0).all()) and bool(((w > 0) & (w < 1)).all()),
      f"e {e.detach().numpy().round(3)}, w {w.detach().numpy().round(4)}")
check("unc loss logged", np.isfinite(d_u.get("unc_loss", np.nan)) and d_u["unc_loss"] >= 0, f"{d_u.get('unc_loss')}")
for name in ("augur.unc_theta", "augur.unc_head.weight"):
    k = [x for x in g_u if x.endswith(name)][0]
    check(f"{name} receives a gradient", g_u[k] is not None and float(g_u[k].abs().sum()) > 0)
pol.eval()
images, img_masks = pol.prepare_images(batch)
state = pol.prepare_state(batch)
args_ = (images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], state)
with torch.no_grad():
    fs.unc_theta.fill_(100.0)
    a_w1 = pol.model.sample_actions(*args_, noise=noise.clone())
    fs.unc = False
    a_off = pol.model.sample_actions(*args_, noise=noise.clone())
    fs.unc = True
check("w = 1 gives the actions of the unweighted model", float((a_w1 - a_off).abs().max()) < 1e-6)
out = Path(tmp) / "ckpt_unc"
out.mkdir()
with torch.no_grad():
    fs.unc_theta.fill_(0.37)
pol._save_pretrained(out)
info = json.load(open(out / "augur_train.json"))
check("augur_train.json records unc", info.get("unc") is True and info["remedy"].get("unc_w") == 1.0)
pol2 = copy.deepcopy(base)
fs2 = AF.load_for_eval(pol2, str(out))
check("reloaded with unc and theta", fs2.unc and abs(float(fs2.unc_theta) - 0.37) < 1e-6)
del pol, pol2, g_u

# ---------------------------------------------------------------- 4
print("\n=== 4. defaults", flush=True)
TA.PCGRAD, TA.LANG_W, TA.UNC_W = False, 0.0, 0.0
r = TA.remedy_info()
check("all three off by default", r["pcgrad"] is False and r["lang_contrast"] is None and r["unc_w"] is None, str(r))

print("\nALL OK" if ok else "\nSOME TESTS FAILED", flush=True)
sys.exit(0 if ok else 1)
