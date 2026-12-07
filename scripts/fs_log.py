"""Imagination-error logging during closed-loop evaluation (conditional analysis, LOG-010).

Enabled by eval_mixed.py when AUGUR_FS_LOG=<dir> is set (eval_plan.py --fs_log sets it per suite).
Nothing about the policy's actions changes: the hook returns z_hat unchanged, the targets use no
random numbers, so episodes follow the same course as without logging.

The policy predicts a new action chunk every n_action_steps env steps (call c at step c x n).
The imagined future of call c is the target of the frame H = 10 env steps (1 s; 10 fps data, one
dataset frame per env step) later, which is the frame seen at call c + H / n. At each call the
target of the current frame is computed (t2, t3), or the flow from the frame H steps earlier (t5),
and the error of the prediction made H steps earlier is recorded with the registered measure
(foresight_error: cosine distance per sample, mean over the K tokens).

Writes <dir>/c<chunk>.npz per rollout (chunk = eval_mixed chunk = results.csv "chunk"):
  err   (C, B) float32, NaN where the future frame was never seen (last H / n calls)
  znorm (C, B) mean L2 norm of the imagined tokens
  step  (C,)   env step of each call
  done  (B, T) bool if the rollout returned it (first True = end of the episode), else absent
  success (B, T) likewise
  tgt   (C, B, K, d) float16, only if AUGUR_FS_SAVE_TGT=1 (LOG-067, D1 data): the target of the frame seen at
        each call (the input of a progress head)
  swe   (C, B) only if AUGUR_SWE_BASIS=<k x D .npy> is set (W1, LOG-053): the error inside the
        action-sensitive subspace S_k, lookahead.sk_error (token-normalised z_hat and target,
        squared norm of their difference projected on the rows of S_k); NaN like err
"""
import os
from pathlib import Path

import numpy as np
import torch

import fs_targets

H_STEPS = 10


class Logger:
    def __init__(self, policy, ckpt_dir, out_dir, env_chunk):
        import augur_foresight as AF

        self.AF = AF
        self.T = fs_targets.Targets(policy, ckpt_dir)
        self.n = int(policy.config.n_action_steps)
        assert H_STEPS % self.n == 0, f"n_action_steps {self.n} does not divide the 1 s horizon"
        self.h = H_STEPS // self.n
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.env_chunk = env_chunk
        self.basis = None
        self.save_tgt = os.environ.get("AUGUR_FS_SAVE_TGT") == "1"  # LOG-067; unset = unchanged behaviour
        self.save_rich = os.environ.get("AUGUR_FS_SAVE_RICH") == "1"  # LOG-069 (D2): 4x4-grid features too
        if os.environ.get("AUGUR_SWE_BASIS"):  # W1 (LOG-053); unset = unchanged behaviour
            dev = next(policy.parameters()).device
            self.basis = torch.from_numpy(np.load(os.environ["AUGUR_SWE_BASIS"])).float().to(dev)
        self.reset()

    def reset(self):
        self.z, self.frames, self.err, self.znorm, self.swe, self.tgts, self.rich = [], [], [], [], [], [], []

    def hook(self, z_hat, images):
        c = len(self.z)
        main = images[0]
        zf = z_hat.detach().float()
        self.z.append(zf)
        self.znorm.append(zf.norm(dim=-1).mean(-1).cpu().numpy())
        self.err.append(np.full(zf.shape[0], np.nan, np.float32))
        self.swe.append(np.full(zf.shape[0], np.nan, np.float32))
        if self.T.target == "t5":
            now = fs_targets.to256(main)
            self.frames.append(now)
            if c >= self.h:
                tgt = self.T.flow_target(self.frames[c - self.h], now)
                self.err[c - self.h] = self.AF.foresight_error(self.z[c - self.h], tgt).cpu().numpy()
                self.frames[c - self.h] = None
        else:
            if self.save_rich:
                t_, r_ = self.T.frame_both(main)
                self.rich.append(r_.detach().to(torch.float16).cpu().numpy())
                if self.save_tgt:
                    self.tgts.append(t_.detach().to(torch.float16).cpu().numpy())
            elif self.save_tgt:
                self.tgts.append(self.T.frame_target(main).detach().to(torch.float16).cpu().numpy())
            if c >= self.h:
                tgt = self.T.frame_target(main)
                self.err[c - self.h] = self.AF.foresight_error(self.z[c - self.h], tgt).cpu().numpy()
                if self.basis is not None:
                    from lookahead import sk_error
                    self.swe[c - self.h] = sk_error(self.z[c - self.h], tgt.to(self.z[c - self.h].device),
                                                    self.basis).cpu().numpy()
        if c >= self.h:
            self.z[c - self.h] = None
        return z_hat

    def flush(self, chunk, ret):
        if not self.err:
            return
        d = {"err": np.stack(self.err), "znorm": np.stack(self.znorm),
             "step": np.arange(len(self.err)) * self.n}
        if self.basis is not None:
            d["swe"] = np.stack(self.swe)
        if self.save_tgt and self.tgts:
            d["tgt"] = np.stack(self.tgts)
        if self.save_rich and self.rich:
            d["rich"] = np.stack(self.rich)
        if isinstance(ret, dict):
            for k in ("done", "success"):
                v = ret.get(k)
                if torch.is_tensor(v):
                    d[k] = v.detach().cpu().numpy().astype(bool)
        np.savez(self.out / f"c{chunk:04d}.npz", **d)
        self.reset()


def install(E, policy, ckpt_dir, env_chunk):
    """Wrap lerobot_eval.rollout so each rollout's log is written under its chunk id."""
    out = os.environ["AUGUR_FS_LOG"]
    import augur_foresight as AF

    if getattr(policy.model, "augur", None) is None:
        print("[fs_log] no foresight module: nothing to log", flush=True)
        return
    log = Logger(policy, ckpt_dir, out, env_chunk)
    AF.ZHAT_HOOK = log.hook
    orig = E.rollout
    counter = {"n": 0}

    def rollout(*a, **k):
        env = k.get("env", a[0] if a else None)
        chunk = env_chunk.get(id(env), 10000 + counter["n"])
        counter["n"] += 1
        log.reset()
        ret = orig(*a, **k)
        log.flush(chunk, ret)
        return ret

    E.rollout = rollout
    print(f"[fs_log] logging imagination error ({log.T.target}, horizon {H_STEPS} steps = {log.h} calls) to {out}", flush=True)
