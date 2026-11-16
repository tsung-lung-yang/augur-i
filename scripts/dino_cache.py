"""DINOv2 feature cache for the T2 foresight target (LOG-007).

For every frame already indexed by scripts/foresight_cache.py (same rows, same futures):
  <out>/<source>_dino.npy   (N, 4, 768) float16: frozen DINOv2 ViT-B/14 (facebook/dinov2-base,
                             Apache-2.0) patch features of the main-camera frame, 224 px input
                             (16x16 patches), mean-pooled per 2x2 quadrant (8x8 patches each).
The T2 target of row r is layer_norm(dino[future[r]]) (scripts/augur_foresight.py, t2_target).
Resumable in chunks of 8,192 rows (<source>_dino_done.npy); writes <source>_dino.complete.
Usage
  python scripts/dino_cache.py --source libero --out ~/augur/data/foresight_cache
  python scripts/dino_cache.py --source ssv2   --out ~/augur/data/foresight_cache --frames ~/augur/data/ssv2_frames
  add --limit_chunks 1 for a smoke test (does not write the .complete marker).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["libero", "ssv2"], required=True)
p.add_argument("--out", required=True)
p.add_argument("--frames", default="~/augur/data/ssv2_frames")
p.add_argument("--repo_id", default="lerobot/libero")
p.add_argument("--camera", default="observation.images.image")
p.add_argument("--model", default="facebook/dinov2-base")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--workers", type=int, default=6)
p.add_argument("--limit_chunks", type=int, default=None)
args = p.parse_args()
out = Path(args.out).expanduser()
dev = "cuda" if torch.cuda.is_available() else "cpu"
CH = 8192

fut = np.load(out / f"{args.source}_future.npy")
assert (fut >= 0).all(), "foresight cache for this source is incomplete"
n = len(fut)
f_arr = out / f"{args.source}_dino.npy"
arr = np.load(f_arr, mmap_mode="r+") if f_arr.exists() else np.lib.format.open_memmap(f_arr, mode="w+", dtype=np.float16, shape=(n, 4, 768))
f_done = out / f"{args.source}_dino_done.npy"
n_ch = (n + CH - 1) // CH
done = np.load(f_done) if f_done.exists() else np.zeros(n_ch, bool)

from transformers import AutoModel  # noqa: E402

net = AutoModel.from_pretrained(args.model).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]


@torch.no_grad()
def feats(img01):  # (B, 3, H, W) in [0, 1] -> (B, 4, 768) float16
    x = F.interpolate(img01.to(dev).float(), size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    x = (x - MEAN) / STD
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        h = net(pixel_values=x).last_hidden_state[:, 1:]  # (B, 256, 768), CLS dropped
    h = h.float()
    b = h.shape[0]
    g = h.view(b, 16, 16, -1)
    q = torch.stack([g[:, :8, :8].mean((1, 2)), g[:, :8, 8:].mean((1, 2)),
                     g[:, 8:, :8].mean((1, 2)), g[:, 8:, 8:].mean((1, 2))], 1)
    return q.cpu().numpy().astype(np.float16)


if args.source == "libero":
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.repo_id)
    assert len(ds) == n

    class Rows(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, j):
            r = int(self.rows[j])
            it = ds[r]
            assert int(it["index"]) == r
            return it[args.camera], r
else:
    from PIL import Image

    rz = np.load(out / "ssv2_rows.npz")
    clip_ids, offsets = rz["clip_ids"], rz["offsets"]
    assert int(offsets[-1]) == n
    frames_dir = Path(args.frames).expanduser()

    class Rows(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, j):
            r = int(self.rows[j])
            ci = int(np.searchsorted(offsets, r, side="right") - 1)
            cid, k = str(clip_ids[ci]), r - int(offsets[ci])
            im = np.asarray(Image.open(frames_dir / cid[-2:] / f"{cid}_{k:02d}.jpg").convert("RGB"))
            return torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255.0, r

print(f"{args.source}: {n} rows, {n_ch} chunks, {int(done.sum())} done, model {args.model}, device {dev}", flush=True)
t0, k_run = time.time(), 0
for c in range(n_ch):
    if done[c]:
        continue
    rows = np.arange(c * CH, min(n, (c + 1) * CH))
    dl = DataLoader(Rows(rows), batch_size=args.batch, shuffle=False, num_workers=args.workers)
    for img, r in dl:
        arr[r.numpy()] = feats(img)
    done[c] = True
    np.save(f_done, done)
    k_run += 1
    el = time.time() - t0
    left = int((~done).sum())
    print(f"  chunk {c + 1}/{n_ch}, {el / 60:.1f} min, eta {el / k_run * left / 60:.0f} min", flush=True)
    if args.limit_chunks and k_run >= args.limit_chunks:
        break
arr.flush()
if done.all() and not args.limit_chunks:
    (out / f"{args.source}_dino.complete").touch()
print(f"{args.source} dino: {int(done.sum())}/{n_ch} chunks", flush=True)
