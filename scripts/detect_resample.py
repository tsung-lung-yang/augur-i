"""Detection-then-resample (LOG-080, reasoning-line backup). Deployable: no simulator lookahead.

Enabled by eval_mixed.py when AUGUR_DR=<N> is set (evaluation only; e.g. AUGUR_DR=8).

Idea. The policy keeps imagining its camera 1 s ahead. When what it then sees departs from what it imagined much
more than usual for this episode, something has gone wrong (a slip, a missed grasp, a pushed object). At that
moment the plan it is following is the one that led there, so instead of drawing one more chunk from the same
place, the policy draws N chunks and executes the one that differs most from its usual draw: it switches to a
different way of doing the step. At every other call it acts exactly as the plain policy.

Detection (per sub-env, at call c >= h, h = 10 / n_action_steps = 2, as fs_log.py):
  err_c = registered foresight error (cosine distance) of the prediction of call c - h against the target of
          the current frame (fs_targets.Targets, exactly as fs_log computes it);
  trigger if this env has >= MIN_HIST earlier errors, err_c >= mu + max(KAPPA * sd, REL * mu) over them, and no
          trigger in the last REFRACT calls.
Resampling: candidate 0 is the plain draw (the policy's own noise, so a call without a trigger in any env is the
plain policy, bit for bit, and the global random stream is untouched); if some env triggers, N - 1 more candidates
come from a dedicated generator (seed 20261212, reset each rollout). A triggered env executes the candidate whose
first H_STEPS actions (the real action dims) are farthest, in mean squared distance, from candidate 0.
Registered constants (LOG-080, chosen before any run, not tuned): KAPPA 1.5, REL 0.1, MIN_HIST 4, REFRACT 4.

Logs (AUGUR_LA_LOGDIR/c<chunk>.npz): err (C, B), trig (C, B), dsel (C, B) distance of the executed candidate from
candidate 0 (0 if not triggered), dmean (C, B) mean distance of the other candidates from candidate 0 (NaN if not
triggered), step (C,), and done / success (B, T) from the rollout.
"""
import os
from pathlib import Path

import numpy as np
import torch

H_STEPS = 10
KAPPA, REL, MIN_HIST, REFRACT = 1.5, 0.1, 4, 4  # LOG-080, registered
SEED = 20261212


def triggers(hist, err, last_trig, c):
    """hist: list of (B,) arrays of earlier errors (NaN = none); err (B,); last_trig (B,) call of the last trigger
    (-inf if none). Returns (B,) bool. Pure numpy (tested in test_p112.py)."""
    H = np.stack(hist) if hist else np.zeros((0, err.shape[0]), np.float32)
    out = np.zeros(err.shape[0], bool)
    for b in range(err.shape[0]):
        h = H[:, b][~np.isnan(H[:, b])]
        if len(h) < MIN_HIST or np.isnan(err[b]) or c - last_trig[b] <= REFRACT:
            continue
        mu, sd = float(h.mean()), float(h.std(ddof=1))
        out[b] = err[b] >= mu + max(KAPPA * sd, REL * mu)
    return out


def pick_far(cands, adim, steps=H_STEPS):
    """cands (N, B, T, A) -> (index (B,), dist of the pick (B,), mean dist of the others (B,)) from candidate 0."""
    x = cands[:, :, :steps, :adim].float()
    d = ((x - x[:1]) ** 2).mean(dim=(2, 3))  # (N, B)
    idx = d.argmax(0)
    n = cands.shape[0]
    others = (d.sum(0) - d.max(0).values) / max(n - 2, 1)
    return idx, d.max(0).values, others


class DR:
    def __init__(self, E, policy, ckpt_dir, n):
        import augur_foresight as AF
        import fs_targets

        self.AF, self.E, self.policy, self.N = AF, E, policy, n
        m = policy.model
        self.m, self.fs = m, m.augur
        self.n = int(policy.config.n_action_steps)
        assert H_STEPS % self.n == 0, f"n_action_steps {self.n} does not divide the 1 s horizon"
        self.h = H_STEPS // self.n
        try:
            self.adim = int(policy.config.output_features["action"].shape[0])
        except Exception:  # noqa: BLE001
            self.adim = 7
        self.T = fs_targets.Targets(policy, ckpt_dir)
        self.orig_sample = m.sample_actions
        m.sample_actions = self.sample_actions
        self.reset()

    def reset(self):
        self.z, self.err, self.trig, self.dsel, self.dmean = [], [], [], [], []
        self.last = None
        self.gen = None
        self.ntrig = 0

    def _noise(self, b, dev):
        if self.gen is None:
            self.gen = torch.Generator(device=dev).manual_seed(SEED)
        cfg = self.policy.config
        return torch.randn((b, cfg.chunk_size, cfg.max_action_dim), generator=self.gen, device=dev)

    @torch.no_grad()
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        c = len(self.z)
        b = state.shape[0]
        if self.last is None:
            self.last = np.full(b, -np.inf)
        err = np.full(b, np.nan, np.float32)
        if c >= self.h:
            tgt = self.T.frame_target(images[0]).float()
            err = self.AF.foresight_error(self.z[c - self.h].to(tgt.device), tgt).cpu().numpy()
            self.z[c - self.h] = None
        trig = triggers(self.err, err, self.last, c) if c >= self.h else np.zeros(b, bool)
        self.err.append(err)
        out = self.orig_sample(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        self.z.append(self.fs.last_pred.detach().float())
        dsel, dmean = np.zeros(b, np.float32), np.full(b, np.nan, np.float32)
        if trig.any() and self.N > 1:
            cands = [out] + [self.orig_sample(images, img_masks, lang_tokens, lang_masks, state,
                                              noise=self._noise(b, out.device), **kwargs) for _ in range(self.N - 1)]
            C = torch.stack(cands)
            idx, dmax, oth = pick_far(C, self.adim)
            t = torch.from_numpy(trig).to(out.device)
            idx = torch.where(t, idx.to(out.device), torch.zeros_like(idx, device=out.device))
            out = C[idx, torch.arange(b, device=out.device)]
            dsel = np.where(trig, dmax.cpu().numpy(), 0).astype(np.float32)
            dmean = np.where(trig, oth.cpu().numpy(), np.nan).astype(np.float32)
            self.last[trig] = c
            self.ntrig += int(trig.sum())
        self.trig.append(trig)
        self.dsel.append(dsel)
        self.dmean.append(dmean)
        return out

    def flush(self, chunk, ret):
        if not self.err:
            return
        d = os.environ.get("AUGUR_LA_LOGDIR")
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)
            extra = {}
            if isinstance(ret, dict):
                for k in ("done", "success"):
                    v = ret.get(k)
                    if torch.is_tensor(v):
                        extra[k] = v.detach().cpu().numpy().astype(bool)
            np.savez(f"{d}/c{chunk:04d}.npz", err=np.stack(self.err), trig=np.stack(self.trig), dsel=np.stack(self.dsel),
                     dmean=np.stack(self.dmean), step=np.arange(len(self.err)) * self.n, **extra)
        self.reset()


def install(E, policy, ckpt_dir):
    n = int(os.environ["AUGUR_DR"])
    assert n >= 1, "AUGUR_DR=<N>, N >= 1 (N = 1: detection logged, no resampling)"
    assert not os.environ.get("AUGUR_FS_LOG") and not os.environ.get("AUGUR_LOOKAHEAD") and not os.environ.get("AUGUR_TTT"), \
        "AUGUR_DR runs alone (no AUGUR_FS_LOG, AUGUR_LOOKAHEAD or AUGUR_TTT)"
    assert getattr(policy.model, "augur", None) is not None, "detection needs a foresight checkpoint"
    dr = DR(E, policy, ckpt_dir, n)
    orig = E.rollout
    counter = {"n": 0}

    def rollout(*a, **k):
        import inspect

        import __main__

        env = inspect.signature(orig).bind_partial(*a, **k).arguments.get("env")
        chunk = getattr(__main__, "ENV_CHUNK", {}).get(id(env), 10000 + counter["n"])
        counter["n"] += 1
        dr.reset()
        ret = None
        try:
            ret = orig(*a, **k)
            return ret
        finally:
            dr.flush(chunk, ret)

    E.rollout = rollout
    print(f"[dr] detection-then-resample: N {n}, horizon {H_STEPS} steps = {dr.h} calls, kappa {KAPPA}, rel {REL}, "
          f"min history {MIN_HIST}, refractory {REFRACT} calls, action dims {dr.adim}", flush=True)
    return dr
