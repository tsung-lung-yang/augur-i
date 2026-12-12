"""CPU tests of scripts/ttt.py and scripts/detect_resample.py on a small synthetic stand-in for the policy (LOG-080).
No LeRobot, no simulator, no GPU:  python scripts/test_p112.py   (prints "all ok")

The stand-in reproduces the interfaces the two modules use: vlm_with_expert.embed_image (called by embed_prefix for
every camera and by the targets), embed_prefix / augur_prefix_only / augur.predict, sample_actions drawing its noise
from the global torch generator when noise is None, fs.last_pred, and fs_targets.Targets.frame_target."""
import os
import sys
import tempfile
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D, K, A, T, MAXA = 16, 4, 7, 50, 12


class VWE:
    def __init__(self, g):
        self.P = torch.randn(3, D, generator=g)
        self.calls_active = []

    def embed_image(self, img):  # (B, 3, 8, 8) -> (B, 4, D)
        x = img.flatten(2).transpose(1, 2).reshape(img.shape[0], 4, 16, 3).mean(2)
        return torch.tanh(x @ self.P)


class FS:
    def __init__(self, g):
        self.k, self.target, self.mode = K, "t3", "tr"
        self.W = torch.randn(D, D, generator=g) / D ** 0.5
        self.queries = torch.randn(K, D, generator=g)
        self.last_pred, self._q0 = None, None

    def predict(self, h):
        return h.float() @ self.W


class Model:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.vlm_with_expert = VWE(g)
        self.augur = FS(g)
        self.Wp = torch.randn(D, D, generator=g) / D ** 0.5
        self.Wa = torch.randn(D, MAXA, generator=g) / D ** 0.5

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        embs = [self.vlm_with_expert.embed_image(im) * D ** 0.5 for im in images]
        e = torch.cat(embs + [state[:, None, :D]], 1)
        self.augur._q0 = e.shape[1]
        q = self.augur.queries[None].expand(e.shape[0], -1, -1)
        e = torch.cat([e, q], 1)
        return e, torch.ones(e.shape[:2], dtype=torch.bool), torch.zeros(e.shape[:2], dtype=torch.bool)

    def augur_prefix_only(self, pe, pp, pa):
        h = torch.tanh(pe @ self.Wp)
        mix = h[:, :-K].mean(1, keepdim=True)
        return torch.cat([h[:, :-K], h[:, -K:] + mix], 1), None

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        pe, pp, pa = self.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        p_out, _ = self.augur_prefix_only(pe, pp, pa)
        self.augur.last_pred = self.augur.predict(p_out[:, self.augur._q0: self.augur._q0 + K])
        if noise is None:
            noise = torch.randn(state.shape[0], T, MAXA)
        base = (p_out[:, :-K].mean(1) @ self.Wa)[:, None]
        return base + 0.3 * noise


class Policy(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)  # some parameter, so requires_grad_ handling is exercised
        self.model = Model(seed)
        self.config = types.SimpleNamespace(n_action_steps=5, chunk_size=T, max_action_dim=MAXA,
                                            output_features={"action": types.SimpleNamespace(shape=(A,))})


class Targets:
    instances = []

    def __init__(self, policy, ckpt_dir, device=None):
        self.policy, self.target = policy, "t3"
        self.seen_active = []
        Targets.instances.append(self)

    def frame_target(self, main):
        import ttt

        vwe = self.policy.model.vlm_with_expert
        e = vwe.embed_image(main)  # goes through the (possibly installed) correction
        live = [o for o in gc_ttt if o.policy is self.policy]
        self.seen_active.append(bool(live and live[0].C.active))
        return torch.nn.functional.layer_norm(e, (D,))


gc_ttt = []
sys.modules["fs_targets"] = types.SimpleNamespace(Targets=Targets)
import augur_foresight  # noqa: E402,F401  (the real module: foresight_error)
import detect_resample as DRM  # noqa: E402
import ttt as TM  # noqa: E402


def frames(b, n_calls, seed):
    """Per-episode image sequences that drift (so the 1 s imagination is wrong), one per sub-env."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(b, 3, 8, 8, generator=g) * 2 - 1
    drift = torch.randn(b, 3, 8, 8, generator=g) * 0.08
    return [(base + drift * c).clamp(-1, 1) for c in range(n_calls)]


def make_E(n_calls=14, seed=5):
    def rollout(env, policy, ep_ids):
        fr = [torch.stack([frames(1, n_calls, seed + 100 * e)[c][0] for e in ep_ids]) for c in range(n_calls)]
        outs = []
        for c in range(n_calls):
            imgs = [fr[c], fr[c].flip(-1)]
            st = torch.cat([torch.full((len(ep_ids), D), 0.01 * c), torch.zeros(len(ep_ids), 4)], 1)
            with torch.inference_mode():  # as LeRobot's rollout may call the policy
                outs.append(policy.model.sample_actions(imgs, [None, None], torch.zeros(1), torch.zeros(1), st))
        return {"actions": torch.stack(outs, 1), "done": torch.zeros(len(ep_ids), n_calls, dtype=torch.bool),
                "success": torch.zeros(len(ep_ids), n_calls, dtype=torch.bool)}

    return types.SimpleNamespace(rollout=rollout)


def plain_run(ep_ids, seed=0):
    torch.manual_seed(123)
    p = Policy(seed)
    out = make_E().rollout(env=None, policy=p, ep_ids=ep_ids)
    return out, torch.get_rng_state()


def ttt_run(ep_ids, eta=TM.ETA, logdir=None):
    torch.manual_seed(123)
    p = Policy(0)
    E = make_E()
    old = TM.ETA
    os.environ["AUGUR_TTT"] = "1"
    for k in ("AUGUR_FS_LOG", "AUGUR_LOOKAHEAD", "AUGUR_DR"):
        os.environ.pop(k, None)
    if logdir:
        os.environ["AUGUR_LA_LOGDIR"] = logdir
    else:
        os.environ.pop("AUGUR_LA_LOGDIR", None)
    try:
        t = TM.install(E, p, "ckpt")
        t.C.eta = eta
        gc_ttt.clear()
        gc_ttt.append(t)
        gam = []
        orig_step = t.C.step

        def step(fn):
            r = orig_step(fn)
            gam.append(t.C.gamma.clone())
            return r

        t.C.step = step
        out = E.rollout(env=None, policy=p, ep_ids=ep_ids)
    finally:
        TM.ETA = old
        os.environ.pop("AUGUR_TTT", None)
    return out, torch.get_rng_state(), gam, t


def test_correction_identity():
    C = TM.Correction()
    for dt in (torch.float32, torch.bfloat16):
        e = torch.randn(3, 5, D).to(dt)
        assert C.apply(e) is e  # inactive
        C.active = True
        C.reset()
        y = C.apply(e)
        assert y.dtype == dt and torch.equal(y, e), "zero correction must be bit-exact"
        C.active = False
    print("ok  correction: inactive and zero correction are identities (fp32, bf16)")


def test_ttt_zero_step_is_plain():
    a, rng_a = plain_run([0, 1, 2])
    b, rng_b, _, _ = ttt_run([0, 1, 2], eta=0.0)
    assert torch.equal(a["actions"], b["actions"]), "eta 0 must give the plain policy's actions"
    assert torch.equal(rng_a, rng_b), "TTT must not touch the global random stream"
    print("ok  ttt: eta 0 reproduces the plain actions bit for bit; global random stream untouched")


def test_ttt_changes_and_reduces_loss():
    with tempfile.TemporaryDirectory() as d:
        a, _ = plain_run([0, 1, 2])
        b, _, gam, t = ttt_run([0, 1, 2], logdir=d)
        assert not torch.equal(a["actions"], b["actions"]), "adaptation must reach the actions"
        f = np.load(os.path.join(d, os.listdir(d)[0]))
        l0, l1 = f["loss0"], f["loss1"]
        ok = ~np.isnan(l0)
        assert ok.sum() == (14 - 2) * 3, ok.sum()
        assert (l1[ok] < l0[ok]).mean() > 0.9, f"a step should lower its own loss: {(l1[ok] < l0[ok]).mean():.2f}"
        ea, ep = f["err_a"], f["err_p"]
        m = ~np.isnan(ea)
        assert m.sum() == (14 - 2) * 3 and np.isnan(ea[-2:]).all()
        assert f["gnorm"].shape == (14, 3) and f["gnorm"][-1].max() > 0
        late = m.copy()
        late[:6] = False
        print(f"ok  ttt: actions change; step lowers its loss in {100 * (l1[ok] < l0[ok]).mean():.0f}% of steps; "
              f"late imagination error adapted {np.nanmean(ea[late]):.4f} vs plain {np.nanmean(ep[late]):.4f}; "
              f"log shapes ok")
        assert all(not s for inst in Targets.instances[-1:] for s in inst.seen_active), "targets must use the correction OFF"
        print("ok  ttt: targets computed with the correction switched off")


def test_ttt_per_sample():
    _, _, gam3, _ = ttt_run([0, 1, 2])
    _, _, gam1, _ = ttt_run([1])
    g3 = torch.stack([g[1] for g in gam3])
    g1 = torch.stack([g[0] for g in gam1])
    assert torch.allclose(g3, g1, atol=1e-5), f"episode 1 adapts differently with other episodes in its batch: {(g3 - g1).abs().max()}"
    print("ok  ttt: an episode's correction does not depend on the other episodes in its batch")


def test_triggers_and_pick():
    hist = [np.array([np.nan, np.nan]), np.array([np.nan, np.nan])] + [np.array([0.10, 0.10]) + 0.01 * i for i in range(4)]
    err = np.array([0.20, 0.12])
    t = DRM.triggers(hist, err, np.array([-np.inf, -np.inf]), 6)
    assert t.tolist() == [True, False], t
    assert DRM.triggers(hist[:5], err, np.array([-np.inf, -np.inf]), 5).tolist() == [False, False]  # 3 errors < MIN_HIST
    assert DRM.triggers(hist, err, np.array([3, -np.inf]), 6).tolist() == [False, False]  # refractory
    c = torch.zeros(4, 2, T, MAXA)
    c[2, 0, :5, :A] = 1.0
    c[1, 1, :5, :A] = 0.5
    c[3, 1, :5, A:] = 9.0  # padded dims must not count
    i, dm, oth = DRM.pick_far(c, A)
    assert i.tolist() == [2, 1], i
    print("ok  dr: trigger rule (threshold, history, refractory) and farthest-candidate pick")


def dr_run(ep_ids, logdir=None, force=None, n=8):
    torch.manual_seed(123)
    p = Policy(0)
    E = make_E()
    os.environ["AUGUR_DR"] = str(n)
    for k in ("AUGUR_FS_LOG", "AUGUR_LOOKAHEAD", "AUGUR_TTT"):
        os.environ.pop(k, None)
    if logdir:
        os.environ["AUGUR_LA_LOGDIR"] = logdir
    else:
        os.environ.pop("AUGUR_LA_LOGDIR", None)
    old = DRM.triggers
    if force is not None:
        DRM.triggers = lambda hist, err, last, c: np.array([c == force[1] and b == force[0] for b in range(len(err))])
    try:
        DRM.install(E, p, "ckpt")
        out = E.rollout(env=None, policy=p, ep_ids=ep_ids)
    finally:
        DRM.triggers = old
        os.environ.pop("AUGUR_DR", None)
    return out, torch.get_rng_state()


def test_dr_plain_and_forced():
    a, rng_a = plain_run([0, 1, 2])
    old = DRM.KAPPA
    DRM.KAPPA = 1e9
    try:
        b, rng_b = dr_run([0, 1, 2])
    finally:
        DRM.KAPPA = old
    assert torch.equal(a["actions"], b["actions"]) and torch.equal(rng_a, rng_b), "no trigger must be the plain policy"
    with tempfile.TemporaryDirectory() as d:
        f_, rng_f = dr_run([0, 1, 2], logdir=d, force=(1, 7))
        diff = (f_["actions"] != a["actions"]).flatten(2).any(-1)  # (B, calls)
        assert diff[1, 7] and not diff[1, :7].any() and not diff[0].any() and not diff[2].any(), diff
        assert torch.equal(rng_a, rng_f), "extra candidates must come from the dedicated generator"
        f = np.load(os.path.join(d, os.listdir(d)[0]))
        assert f["trig"].shape == (14, 3) and f["trig"].sum() == 1 and f["trig"][7, 1]
        assert f["dsel"][7, 1] > f["dmean"][7, 1] > 0 and np.isnan(f["dmean"][7, 0])
        assert f["done"].shape == (3, 14) and np.isnan(f["err"][:2]).all() and not np.isnan(f["err"][2:]).any()
    _, _ = dr_run([0, 1, 2])  # the real rule runs end to end
    print("ok  dr: no trigger = plain policy bit for bit; a forced trigger changes only that env and call; "
          "global random stream untouched; logs ok")


if __name__ == "__main__":
    test_correction_identity()
    test_ttt_zero_step_is_plain()
    test_ttt_changes_and_reduces_loss()
    test_ttt_per_sample()
    test_triggers_and_pick()
    test_dr_plain_and_forced()
    print("all ok")
