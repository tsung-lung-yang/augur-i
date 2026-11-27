"""Weight-space remedies (LOG-008, C-line round 1): weighted averages of saved SmolVLA checkpoints.

  interpolation  --inputs A B --weights 0.7,0.3          (0.3 of the way from A to B)
  checkpoint avg --inputs <run>/checkpoints/025000/... <run>/.../030000/... <run>/.../035000/...
  seed soup      --inputs T0 s0, T0 s1, T0 s2            (uniform weights by default)

Inputs are `pretrained_model` directories of training-time (TR) or no-foresight (T0) runs. Their
model.safetensors hold plain SmolVLA weights with LoRA merged (train_augur.py), so averaging is
done tensor by tensor in float32 and cast back. TR foresight modules do not affect actions, so the
output is written as a no-foresight model (augur_train.json target "none"). TT runs are refused:
their actions depend on the foresight module.

Caveat recorded in LOG-008: the action expert is trained from scratch, so different seeds start
from different random weights; averaging across seeds (a seed soup) is expected to break unless the
runs share an initialisation. Runs with the same seed share it (the expert is created before any
foresight-specific random draw), so same-seed interpolation and checkpoint averaging are the main
weight-space candidates; the seed soup is kept as a control.

Usage
  python scripts/weight_avg.py --out runs/pilot2/weights/<name> --inputs DIR [DIR ...] [--weights w,w,...]
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

p = argparse.ArgumentParser()
p.add_argument("--out")
p.add_argument("--inputs", nargs="+")
p.add_argument("--weights", default=None, help="comma list summing to 1; default uniform")
p.add_argument("--force", action="store_true")
args = p.parse_args()

SKIP = {"model.safetensors", "augur.safetensors", "augur_lora.safetensors", "augur_train.json"}


def info(d):
    f = os.path.join(d, "augur_train.json")
    return json.load(open(f)) if os.path.exists(f) else {"target": "none"}


assert args.out and args.inputs, "--out and --inputs are required"
ins = [os.path.normpath(d) for d in args.inputs]
w = [1.0 / len(ins)] * len(ins) if args.weights is None else [float(x) for x in args.weights.split(",")]
assert len(w) == len(ins), "one weight per input"
assert abs(sum(w) - 1) < 1e-6 and all(x >= 0 for x in w), f"weights must be >= 0 and sum to 1: {w}"
for d in ins:
    assert os.path.exists(os.path.join(d, "model.safetensors")), f"no model.safetensors in {d}"
    i = info(d)
    assert i.get("mode", "tr") != "tt" or i.get("target") in (None, "none"), f"TT run refused: {d}"
if os.path.exists(os.path.join(args.out, "model.safetensors")) and not args.force:
    raise SystemExit(f"{args.out} exists (use --force)")

acc, dtypes = None, {}
for d, wi in zip(ins, w):
    sd = load_file(os.path.join(d, "model.safetensors"))
    if acc is None:
        acc = {k: v.float() * wi for k, v in sd.items()}
        dtypes = {k: v.dtype for k, v in sd.items()}
    else:
        assert set(sd) == set(acc), f"key mismatch in {d}: {sorted(set(sd) ^ set(acc))[:5]}"
        for k, v in sd.items():
            assert v.shape == acc[k].shape, f"shape mismatch {k} in {d}"
            acc[k].add_(v.float(), alpha=wi)
    del sd

os.makedirs(args.out, exist_ok=True)
for f in os.listdir(ins[0]):
    src = os.path.join(ins[0], f)
    if f not in SKIP and os.path.isfile(src):
        shutil.copy2(src, os.path.join(args.out, f))
save_file({k: v.to(dtypes[k]).contiguous() for k, v in acc.items()}, os.path.join(args.out, "model.safetensors"))
i0 = info(ins[0])
meta = {k: i0.get(k) for k in ("aug", "aug_params", "lora_r", "lora_alpha", "lora_targets")}
meta.update({"lora_merged": True, "target": "none",
             "weight_avg": {"inputs": ins, "weights": w, "input_targets": [info(d).get("target") for d in ins]}})
json.dump(meta, open(os.path.join(args.out, "augur_train.json"), "w"), indent=1)

# self-check: one input with weight 1 must reproduce it exactly; otherwise report distances
out = load_file(os.path.join(args.out, "model.safetensors"))
for d, wi in zip(ins, w):
    sd = load_file(os.path.join(d, "model.safetensors"))
    num = sum(float(((out[k].float() - sd[k].float()) ** 2).sum()) for k in sd)
    den = sum(float((sd[k].float() ** 2).sum()) for k in sd)
    print(f"  rel. distance to {d} (weight {wi:.2f}): {(num / den) ** 0.5:.4e}")
    if wi == 1.0:
        assert num == 0.0, "weight-1 copy is not exact"
print(f"wrote {args.out} ({len(acc)} tensors) from {len(ins)} inputs, weights {w}")
