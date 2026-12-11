"""Oracle lookahead pilot (exploratory; LOG-041). Selection among N candidate action chunks with the
SIMULATOR as a perfect world model, scored by the policy's own imagined future.

Enabled by eval_mixed.py when AUGUR_LOOKAHEAD=<mode>:<N> is set, e.g. fs:4, med:4, fs:1, sk:4.
At every new action chunk (every n_action_steps env steps), for a TT foresight policy:
  1. N candidate chunks are sampled with independent noise from a dedicated generator
     (seed 20261206, reset at the start of each rollout). The imagined future z_hat is the same for
     all N (it depends only on the observation).
  2. mode fs: for each candidate k, every sub-env saves its simulator state, executes the first
     H_LA = 10 actions of candidate k (1 s, the foresight horizon; LOG-010), renders the outcome,
     and restores its state. The outcome frame's target is computed as in training and in fs_log
     (fs_targets.Targets.frame_target), and the score is the registered foresight error
     (cosine distance, mean over the K tokens) between z_hat and that target. A candidate whose
     lookahead reaches task success scores -1 (best). The lowest score is executed.
     mode med: no lookahead; the candidate with the smallest mean squared distance (normalised
     action space, whole chunk) to the other candidates (the medoid) is executed. It stands in for
     the policy's own likelihood, which a flow-matching policy does not provide.
     mode sk (LOG-043): as fs, but the score keeps only the action-sensitive subspace S_k: both
     z_hat and the target are normalised per token (as the cosine distance does), flattened, and
     the squared norm of their difference projected on the rows of S_k (AUGUR_LA_BASIS, k x D,
     the basis.npy of s4_projection.py --save_basis) is the score. Success still scores -1.
     AUGUR_LA_BASIS=random:<k> draws a random orthonormal k x D basis (smoke tests only).
     N = 1: the single candidate is executed (the plain policy, with the generator's noise).
     mode rlog (ruler check-up, LOG-054): as fs, every candidate's 1 s outcome is scored by every
     ruler at once: "fs" (registered foresight error), "sk" (S_k error, if AUGUR_LA_BASIS is a file),
     "rk" (a random orthonormal 10 x D basis, the control); and, if AUGUR_LA_PG_BASIS is a file,
     "pg" (LOG-055: the same error inside the progress-coding subspace of pg_basis.py). The EXECUTED candidate is drawn uniformly
     at random from a second dedicated generator (seed 20261206 + 101), so the episode is a plain
     policy run; for each call the scores (B, N, R), the 1 s success flags (B, N) and the pick (B,)
     are written to AUGUR_LA_LOGDIR/c<chunk>.npz (set by eval_plan.py per suite).
     mode prog (LOG-059, direction B): as fs, but each candidate's 1 s outcome target is read by the policy's own
     progress head (a TT model trained with AUGUR_PROG); the candidate with the LARGEST predicted episode
     phase is executed (score = -progress). A candidate whose lookahead reaches success scores -2 (best).
     mode prog with AUGUR_LA_H=<steps> (LOG-066, design D3): the lookahead runs H steps (20 = 2 s, 30 = 3 s) of
     each candidate instead of 10; unset = 10, unchanged behaviour.
     mode bdir3 (LOG-066, design "B + direction 3"): as prog, but the progress choice is used only at calls whose
     direction-3 signal (mean over the N candidates of the 1 s foresight error, the "fsd" of the plog) is at least
     AUGUR_BDIR3_THETA; at the other calls candidate 0 (a plain policy draw) is executed. plog also records "trig".
     mode ceil (LOG-066, per-step ceiling): AUGUR_CEIL_CALL=c, AUGUR_CEIL_K=k. At every call N noises are drawn (so
     the generator stays in step) and candidate 0 is executed, except at call c, where all N candidates are built,
     each is run open loop for 30 steps with outcome frames at 10, 20 and 30 steps (1, 2, 3 s; progress head,
     success so far, and the 1 s foresight error are logged), and candidate k is executed. The rest of the episode
     is the plain policy. Twelve runs (3 calls x 4 candidates) of the same episodes give, per call, the eventual
     outcome of each candidate. Logs: AUGUR_LA_LOGDIR/c<chunk>.npz (prog, succ, fsd, zprog, a0, call, k; from LOG-067
     also tgt, the candidates' outcome targets (B, N, 3, K, d) in float16, so a new progress head can be scored offline).
     LOG-071: AUGUR_CEIL_M=<m> (default 3) runs each candidate open loop for 10 m steps with marks at 1..m s (m <= 5).
     LOG-069 (design D2): with AUGUR_RICH_HEAD=<file>, mode prog scores each outcome with that head applied to the
     outcome's 4x4-grid features (fs_targets.Targets.frame_both) instead of the model's progress head; the ceiling
     (mode ceil, candidate run k = 0 only) also logs those features as "rich" (B, N, 3, 16, d) in float16.
     mode d4 (LOG-067, design D4, N = 1, run with n_action_steps 1): the plain policy with per-env action buffers.
     Every env replans every 5 steps (the plain schedule); at those grid steps the 1 s imagination error of the plan
     made 10 steps earlier is computed as fs_log does (foresight_error of z_hat(t - 10) against the target of the
     current frame). If it is >= AUGUR_D4_THETA, that env replans every 2 steps for the next 10 steps. theta = inf
     gives the plain schedule through the same code (the D4 baseline). Logs per grid step: step, err, trig.
  3. The chosen chunk enters the action queue as usual (its first n_action_steps are executed).
The executed course of an episode is the real one: lookahead steps use the raw LIBERO env
(no LeRobot step, no auto-reset) and every sub-env is restored before the real step.
"""
import copy
import os
import types

import numpy as np
import torch

H_LA = 10
SEED = int(os.environ.get("AUGUR_LA_SEED", "20261206"))  # LOG-046: other seeds for the pass@4 ceiling


# ---------------------------------------------------------------- sub-env side (worker processes)
def _robot_state(e):
    """Simulator-side state that get_sim_state() leaves out but the next steps depend on: the
    solver warm start, and per robot the gripper's smoothed command and the controller's numeric
    attributes. Restoring them makes a step after the lookahead identical to one without it
    (checked on LIBERO with robosuite 1.4: max state difference 0)."""
    inner = e.env
    st = {"warm": inner.sim.data.qacc_warmstart.copy(), "robots": []}
    for r in inner.robots:
        ctrl = {k: copy.deepcopy(v) for k, v in vars(r.controller).items()
                if isinstance(v, (np.ndarray, float, int, bool, np.floating, np.integer))}
        grip = getattr(getattr(r, "gripper", None), "current_action", None)
        st["robots"].append((ctrl, None if grip is None else np.array(grip).copy()))
    return st


def _set_robot_state(e, st):
    inner = e.env
    inner.sim.data.qacc_warmstart[:] = st["warm"]
    for r, (ctrl, grip) in zip(inner.robots, st["robots"]):
        for k, v in ctrl.items():
            setattr(r.controller, k, copy.deepcopy(v))
        if grip is not None:
            r.gripper.current_action = grip.copy()


def _la_save(self):
    e = self._env
    inner = e.env
    self._la_state = (np.array(e.get_sim_state()).copy(), inner.timestep, inner.done, _robot_state(e))
    return True


def _la_restore(self):
    s, ts, dn, rs = self._la_state
    e = self._env
    e.set_init_state(s)
    e.env.timestep, e.env.done = ts, dn
    _set_robot_state(e, rs)
    return True


def _la_rollout(self, all_actions):
    """all_actions: (B, H_LA, A) for the whole batch; this sub-env executes its own row."""
    raw, succ = None, False
    for a in all_actions[self._la_idx]:
        try:
            raw, _, _, _ = self._env.step(np.asarray(a, dtype=np.float64))
        except Exception:  # noqa: BLE001  (e.g. the simulator's own horizon); stop the lookahead here
            break
        if self._env.check_success():
            succ = True
            break
    if raw is None:
        raw = self._env.env._get_observations()
    return self._format_raw_obs(raw), bool(succ)


def _la_rollout_marks(self, all_actions, every):
    """LOG-066: (B, M*every, A); returns [(obs, success so far)] at every `every` steps (M entries). Stepping stops at
    success or at an exception; the later marks then repeat the last observation."""
    out, raw, succ, stop = [], None, False, False
    for i, a in enumerate(all_actions[self._la_idx]):
        if not stop:
            try:
                raw, _, _, _ = self._env.step(np.asarray(a, dtype=np.float64))
            except Exception:  # noqa: BLE001
                stop = True
            if not stop and self._env.check_success():
                succ, stop = True, True
        if (i + 1) % every == 0:
            r = raw if raw is not None else self._env.env._get_observations()
            out.append((self._format_raw_obs(r), bool(succ)))
    return out


def attach(env, idx):
    """Give one LeRobot LiberoEnv (sub-env number idx of its batch) the three lookahead methods."""
    env._la_idx = idx
    env.la_save = types.MethodType(_la_save, env)
    env.la_restore = types.MethodType(_la_restore, env)
    env.la_rollout = types.MethodType(_la_rollout, env)
    env.la_rollout_marks = types.MethodType(_la_rollout_marks, env)
    return env


def wrap_fn(fn, idx):
    def make():
        return attach(fn(), idx)
    return make


# ---------------------------------------------------------------- policy side (main process)
def _stack(obs_list):
    """List of per-env observation dicts -> one batched dict, as the vector env returns it."""
    first = obs_list[0]
    if isinstance(first, dict):
        return {k: _stack([o[k] for o in obs_list]) for k in first}
    return np.stack([np.asarray(o) for o in obs_list])


def medoid(cands):
    """cands: (N, B, T, A) -> (B,) index of the candidate closest on average to the others."""
    n = cands.shape[0]
    c = cands.float().flatten(2)  # (N, B, T*A)
    d = ((c[:, None] - c[None]) ** 2).mean(-1)  # (N, N, B)
    return (d.sum(1) / max(n - 1, 1)).argmin(0)


class Lookahead:
    def __init__(self, E, policy, ckpt_dir, mode, n):
        import augur_foresight as AF
        import fs_targets

        self.E, self.AF, self.policy, self.mode, self.n = E, AF, policy, mode, n
        self.T = (fs_targets.Targets(policy, ckpt_dir)
                  if (mode in ("fs", "sk", "rlog", "prog", "ceil", "bdir3") and n > 1) or mode == "d4" else None)
        if mode in ("prog", "ceil", "bdir3") and n > 1:
            assert getattr(policy.model.augur, "prog", False), f"{mode} lookahead needs a model trained with AUGUR_PROG"
        self.h = int(os.environ.get("AUGUR_LA_H", str(H_LA))) if mode in ("prog", "bdir3") else H_LA  # LOG-066 (D3)
        assert self.h >= 1 and self.h <= policy.config.chunk_size, f"AUGUR_LA_H={self.h}"
        self.ncall = 0
        if mode == "ceil":
            self.ceil_c, self.ceil_k = int(os.environ["AUGUR_CEIL_CALL"]), int(os.environ["AUGUR_CEIL_K"])
            assert 0 <= self.ceil_k < n and 10 * int(os.environ.get("AUGUR_CEIL_M", "3")) <= policy.config.chunk_size  # LOG-071
        if mode == "bdir3":
            self.theta = float(os.environ["AUGUR_BDIR3_THETA"])
        self.rich_head = None
        if mode in ("prog", "bdir3") and n > 1 and os.environ.get("AUGUR_RICH_HEAD"):  # LOG-069 (D2)
            self.rich_head = load_rich_head(os.environ["AUGUR_RICH_HEAD"], next(policy.parameters()).device)
        if mode == "d4":  # LOG-067
            assert n == 1 and int(policy.config.n_action_steps) == 1, "d4 needs d4:1 and --n_action_steps 1"
            self.theta = float(os.environ["AUGUR_D4_THETA"])
            self.imgs = None
            self._d4_reset()

        self.basis = None
        self.rulers, self.rlog, self.rk = [], [], None
        if mode == "rlog":
            self.rulers = ["fs"] + (["sk"] if os.path.isfile(os.environ.get("AUGUR_LA_BASIS", "")) else []) + ["rk"]
            dev0 = next(policy.parameters()).device
            if "sk" in self.rulers:
                self.basis = torch.from_numpy(np.load(os.environ["AUGUR_LA_BASIS"])).float().to(dev0)
            self.pg = None
            if os.path.isfile(os.environ.get("AUGUR_LA_PG_BASIS", "")):
                self.rulers.append("pg")
                self.pg = torch.from_numpy(np.load(os.environ["AUGUR_LA_PG_BASIS"])).float().to(dev0)
        if mode == "sk" and n > 1:
            dev = next(policy.parameters()).device
            spec = os.environ["AUGUR_LA_BASIS"]
            if spec.startswith("random:"):
                self.basis = int(spec.split(":")[1])  # built at the first call, once D is known
            else:
                self.basis = torch.from_numpy(np.load(spec)).float().to(dev)
        self.env = self.pre = self.post = self.env_pre = self.env_post = None
        self.gen = None
        self.z = None
        self.stats = {"calls": 0, "succ_pick": 0, "trig": 0}
        self._orig_chunk = policy._get_action_chunk
        policy._get_action_chunk = self.chunk
        AF.ZHAT_HOOK = self.hook
        orig = E.rollout

        def rollout(*a, **k):
            import inspect

            bound = inspect.signature(orig).bind_partial(*a, **k).arguments
            self.env = bound.get("env")
            self.pre, self.post = bound.get("preprocessor"), bound.get("postprocessor")
            self.env_pre, self.env_post = bound.get("env_preprocessor"), bound.get("env_postprocessor")
            assert self.pre is not None and self.post is not None, "rollout called without processors"
            dev = next(policy.parameters()).device
            self.gen = torch.Generator(device=dev).manual_seed(SEED)
            self.pgen = torch.Generator().manual_seed(SEED + 101)
            self.rlog = []
            self.ncall = 0
            if self.mode == "d4":
                self._d4_reset()
            out = orig(*a, **k)
            if self.mode in ("prog", "bdir3") and self.rlog and os.environ.get("AUGUR_LA_LOGDIR"):  # LOG-062 diagnostics
                import __main__

                c = getattr(__main__, "ENV_CHUNK", {}).get(id(self.env), -1)
                d = os.environ["AUGUR_LA_LOGDIR"]
                os.makedirs(d, exist_ok=True)
                extra = {"trig": np.stack([x[5] for x in self.rlog])} if self.mode == "bdir3" else {}
                np.savez(f"{d}/c{c:04d}.npz", prog=np.stack([x[0] for x in self.rlog]),
                         succ=np.stack([x[1] for x in self.rlog]), pick=np.stack([x[2] for x in self.rlog]),
                         zprog=np.stack([x[3] for x in self.rlog]), fsd=np.stack([x[4] for x in self.rlog]), **extra)
            if self.mode == "d4" and self.dlog and os.environ.get("AUGUR_LA_LOGDIR"):  # LOG-067
                import __main__

                c = getattr(__main__, "ENV_CHUNK", {}).get(id(self.env), -1)
                d = os.environ["AUGUR_LA_LOGDIR"]
                os.makedirs(d, exist_ok=True)
                np.savez(f"{d}/c{c:04d}.npz", step=np.array([x[0] for x in self.dlog]),
                         err=np.stack([x[1] for x in self.dlog]), trig=np.stack([x[2] for x in self.dlog]))
            if self.mode == "ceil" and os.environ.get("AUGUR_LA_LOGDIR"):  # LOG-066 per-step ceiling
                import __main__

                c = getattr(__main__, "ENV_CHUNK", {}).get(id(self.env), -1)
                d = os.environ["AUGUR_LA_LOGDIR"]
                os.makedirs(d, exist_ok=True)
                if self.rlog:
                    np.savez(f"{d}/c{c:04d}.npz", ncall=self.ncall, **{q: np.stack([x[q] for x in self.rlog]) for q in self.rlog[0]})
                else:  # the probe call was never reached: every env of the chunk ended before it
                    np.savez(f"{d}/c{c:04d}.npz", ncall=self.ncall, missing=True)
            if self.mode == "rlog" and self.rlog and os.environ.get("AUGUR_LA_LOGDIR"):
                import __main__

                c = getattr(__main__, "ENV_CHUNK", {}).get(id(self.env), -1)
                d = os.environ["AUGUR_LA_LOGDIR"]
                os.makedirs(d, exist_ok=True)
                np.savez(f"{d}/c{c:04d}.npz", rulers=np.array(self.rulers),
                         score=np.stack([x[0] for x in self.rlog]), succ=np.stack([x[1] for x in self.rlog]),
                         pick=np.stack([x[2] for x in self.rlog]))
            return out

        E.rollout = rollout

    def hook(self, z_hat, images):
        self.z = z_hat.detach()
        if self.mode == "d4":
            self.imgs = images
        return z_hat

    def _noise(self, b):
        cfg = self.policy.config
        dev = next(self.policy.parameters()).device
        return torch.randn((b, cfg.chunk_size, cfg.max_action_dim), generator=self.gen, device=dev)

    def _targets(self, obs, both=False):
        """Outcome frames through the same observation pipeline as the rollout, then the target
        (both=True: (target, 4x4-grid features), LOG-069)."""
        o = self.E.preprocess_observation(obs)
        b = self.env.num_envs
        for name in ("task_description", "task"):
            try:
                o["task"] = list(self.env.call(name))
                break
            except (AttributeError, NotImplementedError):
                continue
        else:
            o["task"] = [""] * b
        if self.env_pre is not None:
            o = self.env_pre(o)
        o = self.pre(o)
        images, _ = self.policy.prepare_images(o)
        if both:
            return self.T.frame_both(images[0])
        return self.T.frame_target(images[0])

    def _env_action(self, a):
        a = self.post(a)
        if self.env_post is not None:
            a = self.env_post({"action": a})["action"]
        return a.detach().float().cpu().numpy()

    @torch.no_grad()
    def chunk(self, batch, noise=None, **kwargs):
        b = batch["observation.state"].shape[0]
        if self.mode == "ceil" and self.n > 1:
            return self._ceil(batch, b, kwargs)
        if self.mode == "d4":
            return self._d4(batch, b, kwargs)
        cands, z = [], None
        for _ in range(self.n):
            self.z = None
            cands.append(self._orig_chunk(batch, self._noise(b), **kwargs))
            z = self.z if z is None else z
        if self.n == 1:
            return cands[0]
        C = torch.stack(cands)  # (N, B, T, A)
        self.stats["calls"] += 1
        if self.mode == "med":
            pick = medoid(C)
        elif self.mode == "rlog":
            assert z is not None, "no imagined future captured: is this a TT foresight policy?"
            env = self.env
            env.call("la_save")
            R = len(self.rulers)
            score = torch.zeros((b, self.n, R))
            succ_all = torch.zeros((b, self.n), dtype=torch.bool)
            for k in range(self.n):
                acts = np.stack([self._env_action(C[k, :, t]) for t in range(H_LA)], axis=1)
                res = env.call("la_rollout", acts)
                env.call("la_restore")
                tgt = self._targets(_stack([r[0] for r in res])).to(z.device)
                for j, name in enumerate(self.rulers):
                    if name == "fs":
                        s = self.AF.foresight_error(z, tgt).float().cpu()
                    elif name == "sk":
                        s = sk_error(z, tgt, self.basis).cpu()
                    elif name == "pg":
                        s = sk_error(z, tgt, self.pg).cpu()
                    else:
                        if self.rk is None:
                            g = torch.Generator().manual_seed(SEED + 202)
                            q = torch.linalg.qr(torch.randn(z[0].numel(), 10, generator=g))[0]
                            self.rk = q.T.contiguous().to(z.device)
                        s = sk_error(z, tgt, self.rk).cpu()
                    score[:, k, j] = s
                succ_all[:, k] = torch.tensor([r[1] for r in res])
            pick = torch.randint(0, self.n, (b,), generator=self.pgen)
            self.rlog.append((score.numpy(), succ_all.numpy(), pick.numpy()))
        else:
            assert z is not None, "no imagined future captured: is this a TT foresight policy?"
            env = self.env
            env.call("la_save")
            score = torch.full((b, self.n), float("inf"))
            pg = self.mode in ("prog", "bdir3")
            plog = pg and bool(os.environ.get("AUGUR_LA_LOGDIR"))
            if plog or self.mode == "bdir3":  # LOG-062: raw progress, success, imagination progress and disagreement
                p_raw = torch.zeros((b, self.n))
                f_raw = torch.zeros((b, self.n))
                s_all = torch.zeros((b, self.n), dtype=torch.bool)
            for k in range(self.n):
                acts = np.stack([self._env_action(C[k, :, t]) for t in range(self.h)], axis=1)  # (B, h, A)
                res = env.call("la_rollout", acts)
                env.call("la_restore")
                if self.rich_head is not None:
                    tgt, rich = self._targets(_stack([r[0] for r in res]), both=True)
                else:
                    tgt = self._targets(_stack([r[0] for r in res]))
                if pg:
                    if self.rich_head is not None:  # LOG-069 (D2)
                        s = -rich_progress(self.rich_head, rich)
                    else:
                        s = -policy_progress(self.policy, tgt.to(z.device))
                    if plog or self.mode == "bdir3":
                        p_raw[:, k] = -s
                        f_raw[:, k] = self.AF.foresight_error(z, tgt.to(z.device)).float().cpu()
                elif self.mode == "sk":
                    if isinstance(self.basis, int):
                        g = torch.Generator().manual_seed(SEED)
                        q = torch.linalg.qr(torch.randn(z[0].numel(), self.basis, generator=g))[0]
                        self.basis = q.T.contiguous().to(z.device)
                    s = sk_error(z, tgt.to(z.device), self.basis).cpu()
                else:
                    s = self.AF.foresight_error(z, tgt.to(z.device)).float().cpu()
                succ = torch.tensor([r[1] for r in res])
                if plog or self.mode == "bdir3":
                    s_all[:, k] = succ
                s[succ] = -2.0 if pg else -1.0
                self.stats["succ_pick"] += int(succ.sum())
                score[:, k] = s
            pick = score.argmin(1)
            trig = None
            if self.mode == "bdir3":  # LOG-066: choose only where the direction-3 signal is high
                trig = f_raw.mean(1) >= self.theta
                pick = torch.where(trig, pick, torch.zeros_like(pick))
                self.stats["trig"] += int(trig.sum())
            if plog:
                zp = policy_progress(self.policy, z)
                rec = (p_raw.numpy(), s_all.numpy(), pick.numpy(), zp.numpy(), f_raw.numpy())
                self.rlog.append(rec + ((trig.numpy(),) if trig is not None else ()))
        return C[pick.to(C.device), torch.arange(b, device=C.device)]


@torch.no_grad()
def _ceil_impl(self, batch, b, kwargs):
    """LOG-066 per-step ceiling (mode ceil): see the module docstring."""
    noises = [self._noise(b) for _ in range(self.n)]
    c = self.ncall
    self.ncall += 1
    if c != self.ceil_c:
        self.z = None
        return self._orig_chunk(batch, noises[0], **kwargs)
    cands, z = [], None
    for k in range(self.n):
        self.z = None
        cands.append(self._orig_chunk(batch, noises[k], **kwargs))
        z = self.z if z is None else z
    assert z is not None, "no imagined future captured: is this a TT foresight policy?"
    C = torch.stack(cands)  # (N, B, T, A)
    self.stats["calls"] += 1
    env = self.env
    env.call("la_save")
    M, EV = int(os.environ.get("AUGUR_CEIL_M", "3")), 10  # LOG-071: AUGUR_CEIL_M=5 marks 1..5 s
    P = torch.zeros((b, self.n, M))
    S = torch.zeros((b, self.n, M), dtype=torch.bool)
    F = torch.zeros((b, self.n))
    TG = [[None] * M for _ in range(self.n)]
    RI = [[None] * M for _ in range(self.n)]
    keep_rich = self.ceil_k == 0 and self.T.target == "t3"  # LOG-069: the candidates are the same in every run
    for k in range(self.n):
        acts = np.stack([self._env_action(C[k, :, t]) for t in range(M * EV)], axis=1)  # (B, 30, A)
        res = env.call("la_rollout_marks", acts, EV)
        env.call("la_restore")
        for m in range(M):
            if keep_rich:
                tgt, rich = self._targets(_stack([r[m][0] for r in res]), both=True)
                RI[k][m] = rich.detach().to(torch.float16).cpu()
            else:
                tgt = self._targets(_stack([r[m][0] for r in res]))
            tgt = tgt.to(z.device)
            P[:, k, m] = policy_progress(self.policy, tgt)
            TG[k][m] = tgt.detach().to(torch.float16).cpu()
            S[:, k, m] = torch.tensor([r[m][1] for r in res])
            if m == 0:
                F[:, k] = self.AF.foresight_error(z, tgt).float().cpu()
    self.rlog.append({"call": np.int64(c), "k": np.int64(self.ceil_k), "prog": P.numpy(), "succ": S.numpy(),
                      "fsd": F.numpy(), "zprog": policy_progress(self.policy, z).numpy(),
                      "a0": C[:, :, 0].float().cpu().numpy().transpose(1, 0, 2),
                      "tgt": torch.stack([torch.stack(TG[k], 1) for k in range(self.n)], 1).numpy(),  # (B, N, M, K, d)
                      **({"rich": torch.stack([torch.stack(RI[k], 1) for k in range(self.n)], 1).numpy()} if keep_rich else {})})
    return C[self.ceil_k]


Lookahead._ceil = _ceil_impl


def _d4_reset(self):
    self.dstep, self.buf, self.pos, self.short_until, self.zgrid, self.dlog = 0, None, None, None, {}, []


@torch.no_grad()
def _d4_impl(self, batch, b, kwargs):
    """LOG-067 design D4 (mode d4): see the module docstring."""
    st = self.dstep
    self.dstep += 1
    if self.buf is None or self.buf.shape[0] != b:
        self.pos = torch.full((b,), 10 ** 6, dtype=torch.long)
        self.short_until = torch.full((b,), -1, dtype=torch.long)
        self.buf = None
    grid = st % 5 == 0
    need = torch.full((b,), grid, dtype=torch.bool) | ((self.short_until > st) & (self.pos >= 2))
    if need.any():
        self.z, self.imgs = None, None
        new = self._orig_chunk(batch, self._noise(b), **kwargs)
        dev = new.device
        if self.buf is None:
            self.buf = new.clone()
        else:
            self.buf[need.to(dev)] = new[need.to(dev)]
        self.pos[need] = 0
        if grid:
            assert self.z is not None and self.imgs is not None, "d4 needs a TT foresight policy"
            err = torch.full((b,), float("nan"))
            trig = torch.zeros((b,), dtype=torch.bool)
            if st - 10 in self.zgrid:
                tgt = self.T.frame_target(self.imgs[0])
                err = self.AF.foresight_error(self.zgrid[st - 10].to(tgt.device), tgt).float().cpu()
                trig = err >= self.theta
                self.short_until[trig] = st + 10
                self.stats["trig"] += int(trig.sum())
            self.zgrid[st] = self.z.detach()
            self.zgrid.pop(st - 15, None)
            self.dlog.append((st, err.numpy(), trig.numpy()))
    dev = self.buf.device
    a = self.buf[torch.arange(b, device=dev), self.pos.to(dev)]
    self.pos += 1
    out = self.buf.clone()
    out[:, 0] = a
    return out


Lookahead._d4_reset = _d4_reset
Lookahead._d4 = _d4_impl


def load_rich_head(path, device):
    """LOG-069: Linear(16 d, 256) -> GELU -> Linear(256, 1) from a safetensors file written by r1_d2.py."""
    from safetensors.torch import load_file

    sd = load_file(path)
    h = torch.nn.Sequential(torch.nn.Linear(sd["0.weight"].shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 1))
    h.load_state_dict({k: v.float() for k, v in sd.items()})
    return h.to(device).eval()


@torch.no_grad()
def rich_progress(head, rich):
    """LOG-069: predicted success value of each outcome from its 4x4-grid features, (B,) on the CPU."""
    p = next(head.parameters())
    return torch.sigmoid(head(rich.to(p.device, p.dtype).flatten(1))).squeeze(-1).float().cpu()


@torch.no_grad()
def policy_progress(policy, tgt):
    """Direction B (LOG-059): predicted episode phase of each outcome target, (B,) on the CPU."""
    return policy.model.augur.progress(tgt).float().cpu()


def sk_error(z, tgt, basis):
    """Squared distance inside S_k between token-normalised z_hat and target: (B,)."""
    zu = torch.nn.functional.normalize(z.float(), dim=-1).flatten(1)
    tu = torch.nn.functional.normalize(tgt.float(), dim=-1).flatten(1)
    assert zu.shape[1] == basis.shape[1], f"S_k basis has D={basis.shape[1]}, z_hat has {zu.shape[1]}"
    return ((zu - tu) @ basis.T).pow(2).sum(1)


def install(E, policy, ckpt_dir):
    spec = os.environ["AUGUR_LOOKAHEAD"]
    mode, n = spec.split(":")
    n = int(n)
    assert mode in ("fs", "med", "sk", "rlog", "prog", "ceil", "bdir3", "d4") and n >= 1, \
        f"AUGUR_LOOKAHEAD={spec}: use fs:<N>, med:<N>, sk:<N>, rlog:<N>, prog:<N>, ceil:<N>, bdir3:<N> or d4:1"
    if getattr(policy.model, "augur", None) is None or policy.model.augur.mode != "tt":
        assert mode == "med" or n == 1, "fs/sk lookahead needs a TT foresight policy"
    la = Lookahead(E, policy, ckpt_dir, mode, n)
    print(f"[lookahead] mode {mode}, N {n}, horizon {la.h} steps, seed {SEED}", flush=True)
    return la
