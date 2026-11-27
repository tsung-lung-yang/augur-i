"""Do two runs share their initialisation? Cosine similarity of the action-expert weights (trained
from scratch) between saved checkpoints. Runs from the same seed should be far more similar than
runs from different seeds; weight averaging across runs is only expected to work in the first case
(LOG-008). Prints a table; CPU only, about a minute.

Usage: python scripts/weight_similarity.py CKPT_DIR [CKPT_DIR ...]
"""
import itertools
import os
import sys

import torch
from safetensors.torch import load_file

dirs = sys.argv[1:]
assert len(dirs) >= 2, "need at least two checkpoint directories"


def expert(d):
    sd = load_file(os.path.join(d, "model.safetensors"))
    keys = sorted(k for k in sd if "lm_expert" in k and sd[k].ndim == 2)
    assert keys, f"no action-expert matrices found in {d}"
    return torch.cat([sd[k].float().flatten() for k in keys]), len(keys)


vec = {}
for d in dirs:
    vec[d], n = expert(d)
print(f"action-expert matrices per checkpoint: {n}")
print(f"{'A':60s} {'B':60s} cos")
for a, b in itertools.combinations(dirs, 2):
    c = float(torch.nn.functional.cosine_similarity(vec[a][None], vec[b][None]))
    print(f"{a[-60:]:60s} {b[-60:]:60s} {c:.4f}")
