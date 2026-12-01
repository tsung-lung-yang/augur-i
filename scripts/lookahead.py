"""Oracle lookahead pilot (exploratory; LOG-041). Selection among N candidate action chunks with the
SIMULATOR as a perfect world model, scored by the policy's own imagined future.

Enabled by eval_mixed.py when AUGUR_LOOKAHEAD=<mode>:<N> is set, e.g. fs:4, med:4, fs:1.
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
     N = 1: the single candidate is executed (the plain policy, with the generator's noise).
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
SEED = 20261206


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


def attach(env, idx):
    """Give one LeRobot LiberoEnv (sub-env number idx of its batch) the three lookahead methods."""
    env._la_idx = idx
    env.la_save = types.MethodType(_la_save, env)
    env.la_restore = types.MethodType(_la_restore, env)
    env.la_rollout = types.MethodType(_la_rollout, env)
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
        self.T = fs_targets.Targets(policy, ckpt_dir) if mode == "fs" and n > 1 else None
        self.env = self.pre = self.post = self.env_pre = self.env_post = None
        self.gen = None
        self.z = None
        self.stats = {"calls": 0, "succ_pick": 0}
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
            return orig(*a, **k)

        E.rollout = rollout

    def hook(self, z_hat, images):
        self.z = z_hat.detach()
        return z_hat

    def _noise(self, b):
        cfg = self.policy.config
        dev = next(self.policy.parameters()).device
        return torch.randn((b, cfg.chunk_size, cfg.max_action_dim), generator=self.gen, device=dev)

    def _targets(self, obs):
        """Outcome frames through the same observation pipeline as the rollout, then the target."""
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
        return self.T.frame_target(images[0])

    def _env_action(self, a):
        a = self.post(a)
        if self.env_post is not None:
            a = self.env_post({"action": a})["action"]
        return a.detach().float().cpu().numpy()

    @torch.no_grad()
    def chunk(self, batch, noise=None, **kwargs):
        b = batch["observation.state"].shape[0]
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
        else:
            assert z is not None, "no imagined future captured: is this a TT foresight policy?"
            env = self.env
            env.call("la_save")
            score = torch.full((b, self.n), float("inf"))
            for k in range(self.n):
                acts = np.stack([self._env_action(C[k, :, t]) for t in range(H_LA)], axis=1)  # (B, H_LA, A)
                res = env.call("la_rollout", acts)
                env.call("la_restore")
                tgt = self._targets(_stack([r[0] for r in res]))
                s = self.AF.foresight_error(z, tgt.to(z.device)).float().cpu()
                succ = torch.tensor([r[1] for r in res])
                s[succ] = -1.0
                self.stats["succ_pick"] += int(succ.sum())
                score[:, k] = s
            pick = score.argmin(1)
        return C[pick.to(C.device), torch.arange(b, device=C.device)]


def install(E, policy, ckpt_dir):
    spec = os.environ["AUGUR_LOOKAHEAD"]
    mode, n = spec.split(":")
    n = int(n)
    assert mode in ("fs", "med") and n >= 1, f"AUGUR_LOOKAHEAD={spec}: use fs:<N> or med:<N>"
    if getattr(policy.model, "augur", None) is None or policy.model.augur.mode != "tt":
        assert mode == "med" or n == 1, "fs lookahead needs a TT foresight policy"
    la = Lookahead(E, policy, ckpt_dir, mode, n)
    print(f"[lookahead] mode {mode}, N {n}, horizon {H_LA} steps, seed {SEED}", flush=True)
    return la
