"""Future-frame index for a shorter foresight horizon (C6 test, LOG-008 Section 9 / LOG-009).

The registered cache (scripts/foresight_cache.py) stores, per LIBERO row i,
  libero_future.npy[i] = min(i + 10, last row of i's episode)   (global row index)
  libero_valid.npy[i]  = (i + 10 <= last row of i's episode)
From it the 5-frame (0.5 s) version follows exactly, without reading the dataset:
  if valid10[i]: the episode ends at or after i + 10, so future5 = i + 5 and valid5 = True
  else:          the episode ends at future10[i], so future5 = min(i + 5, future10[i]) and
                 valid5 = (i + 5 <= future10[i])
T2 (DINO) and T3 (VLM latent) targets are read from per-frame caches at the future index, so
only the index changes. T5 flow is cached for the 1 s pair and is not supported.

Usage: python scripts/make_horizon_cache.py [--cache ~/augur/data/foresight_cache] [--h 5]
Writes libero_future_h5.npy and libero_valid_h5.npy next to the registered files.
"""
import argparse
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--cache", default="~/augur/data/foresight_cache")
p.add_argument("--h", type=int, default=5)
args = p.parse_args()
c = os.path.expanduser(args.cache)
H = 10
assert 0 < args.h < H
f10 = np.load(os.path.join(c, "libero_future.npy")).astype(np.int64)
v10 = np.load(os.path.join(c, "libero_valid.npy")).astype(bool)
i = np.arange(len(f10))
assert (f10 >= i).all(), "future index before its own row"
assert (f10[v10] == i[v10] + H).all(), "valid rows must point exactly 10 frames ahead"
assert (f10[~v10] < i[~v10] + H).all(), "invalid rows must point to the episode end"
end = np.where(v10, np.maximum(i + H, f10), f10)  # last row of the episode, or a lower bound when valid
f = np.minimum(i + args.h, end)
v = (i + args.h) <= end
assert v[v10].all(), "a 10-frame-valid row must be 5-frame-valid"
np.save(os.path.join(c, f"libero_future_h{args.h}.npy"), f.astype(f10.dtype))
np.save(os.path.join(c, f"libero_valid_h{args.h}.npy"), v)
print(f"wrote libero_future_h{args.h}.npy / libero_valid_h{args.h}.npy: {len(f)} rows, "
      f"valid {v.mean():.4f} (10-frame valid {v10.mean():.4f})")
