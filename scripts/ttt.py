"""Test-time self-adaptation from the imagination error (LOG-080, generalization-line backup).

Enabled by eval_mixed.py when AUGUR_TTT=1 is set (evaluation only; nothing is trained beforehand).

Idea. Under a new perturbation the policy's 1 s imagination of its own camera becomes wrong. That error is a
free, label-free signal available at test time: 1 s after each prediction the frame it predicted is seen. Each
episode gets its own small correction of the image features, adapted online to make the imagination right again;
the action expert reads the same corrected image features (through the prefix it attends to), so the
correction reaches the actions. The correction is reset at the start of every rollout.

What is adapted. A per-sample affine map on the connector output of every camera image (the image tokens the VLM
and the action expert read), before SmolVLA's sqrt(D) scale:  e' = e * (1 + gamma_b) + beta_b * rms(e_b),
gamma_b, beta_b in R^D, one pair per sub-env (episode). The vision tower and all weights stay frozen. Because the
parameters are per sample and the loss is a sum over samples, every episode adapts only on its own frames: the
result does not depend on which other variants share its batch.

When. The policy predicts a new chunk every n_action_steps = 5 env steps (call c); the imagined future of call c
is the target of the frame seen at call c + h, h = 10 / 5 = 2 (as fs_log.py). At call c >= h:
  1. the target of the current main frame is computed exactly as fs_log does (fs_targets.Targets, EMA weights),
     with the correction switched OFF (the target is the unadapted representation, so it cannot collapse);
  2. one step: the prediction of call c - h is recomputed from its stored inputs with the CURRENT correction,
     loss_b = MSE(z_hat_b, target_b) (the training loss), and gamma_b, beta_b move by
     -ETA * g / rms(g) per sample (normalised step), then decay by DECAY and are clipped to +/- CLIP;
  3. the chunk of call c is generated with the updated correction.
Registered constants (LOG-080, chosen before any run, not tuned): ETA 0.005, DECAY 0.98, CLIP 0.3.

Mechanism data, per call (AUGUR_LA_LOGDIR/c<chunk>.npz, set by eval_plan.py per suite):
  err_a (C, B)  registered foresight error (cosine distance) of the adapted prediction of call c against the
                target of the frame h calls later (NaN where never seen)
  err_p (C, B)  the same for the prediction of call c WITHOUT the correction (one extra prefix pass, no gradient)
  loss0, loss1 (C, B)  the step's loss before and after the step (on the same stored inputs; NaN for c < h)
  gnorm (C, B)  rms of the correction (gamma and beta together) after the step
  step  (C,)    env step of each call
"""
import os
from pathlib import Path

import numpy as np
import torch

H_STEPS = 10
ETA, DECAY, CLIP = 0.005, 0.98, 0.3  # LOG-080, registered


class Correction:
    """Per-sample affine correction of image embeddings. Pure torch; no policy needed (tested in test_p112.py)."""

    def __init__(self, eta=ETA, decay=DECAY, clip=CLIP):
        self.eta, self.decay, self.clip = eta, decay, clip
        self.gamma = self.beta = None
        self.active = False

    def reset(self):
        self.gamma = self.beta = None

    def ensure(self, b, d, device):
        if self.gamma is None or self.gamma.shape != (b, 1, d) or self.gamma.device != device:
            self.gamma = torch.zeros(b, 1, d, device=device, dtype=torch.float32)
            self.beta = torch.zeros(b, 1, d, device=device, dtype=torch.float32)

    def apply(self, emb):
        """emb (B, N, D) -> corrected embedding, same dtype. Identity (bit-exact) when inactive or zero."""
        if not self.active:
            return emb
        b, _, d = emb.shape
        self.ensure(b, d, emb.device)
        e = emb.detach().float()
        rms = e.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        return (e * (1 + self.gamma) + self.beta * rms).to(emb.dtype)

    def step(self, loss_fn):
        """loss_fn() -> (B,) per-sample loss computed through apply(); one normalised step per sample.
        Returns (loss before, loss after) as (B,) CPU tensors."""
        # LeRobot's rollout may run the policy under torch.inference_mode(); gradients need it off, and tensors made
        # inside it (the correction itself, if created there) are cloned into normal tensors first.
        with torch.inference_mode(False):
            self.gamma, self.beta = self.gamma.clone(), self.beta.clone()
            self.gamma.requires_grad_(True)
            self.beta.requires_grad_(True)
            try:
                with torch.enable_grad():
                    per = loss_fn()
                    g_g, g_b = torch.autograd.grad(per.sum(), [self.gamma, self.beta])
            finally:
                self.gamma.requires_grad_(False)
                self.beta.requires_grad_(False)
        with torch.inference_mode(False), torch.no_grad():
            g = torch.cat([g_g, g_b], -1)  # (B, 1, 2D)
            r = g.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
            self.gamma = ((self.gamma - self.eta * g_g / r) * self.decay).clamp(-self.clip, self.clip)
            self.beta = ((self.beta - self.eta * g_b / r) * self.decay).clamp(-self.clip, self.clip)
            after = loss_fn()
        return per.detach().float().cpu(), after.detach().float().cpu()

    def rms(self):
        return torch.cat([self.gamma, self.beta], -1).pow(2).mean(dim=(1, 2)).sqrt().cpu()


class TTT:
    def __init__(self, E, policy, ckpt_dir):
        import augur_foresight as AF
        import fs_targets

        self.AF, self.E, self.policy = AF, E, policy
        m = policy.model
        self.m, self.fs, self.vwe = m, m.augur, m.vlm_with_expert
        self.k = self.fs.k
        self.n = int(policy.config.n_action_steps)
        assert H_STEPS % self.n == 0, f"n_action_steps {self.n} does not divide the 1 s horizon"
        self.h = H_STEPS // self.n
        for p in policy.parameters():  # frozen: gradients are taken with respect to the correction only
            p.requires_grad_(False)
        self.C = Correction()
        orig_embed = self.vwe.embed_image

        def embed_image(image):
            with torch.no_grad():
                e = orig_embed(image)
            return self.C.apply(e)

        self.vwe.embed_image = embed_image  # instance attribute: SmolVLA's embed_prefix calls self.vlm_with_expert.embed_image
        self.T = fs_targets.Targets(policy, ckpt_dir)  # t3 targets call vwe.embed_image: run with the correction off
        self.orig_sample = m.sample_actions
        m.sample_actions = self.sample_actions
        self.reset()

    def reset(self):
        self.C.reset()
        self.inputs, self.za, self.zp = [], [], []
        self.err_a, self.err_p, self.l0, self.l1, self.gn = [], [], [], [], []

    def _pred(self, inputs):
        images, img_masks, lang_tokens, lang_masks, state = inputs
        pe, pp, pa = self.m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        p_out, _ = self.m.augur_prefix_only(pe, pp, pa)
        return self.fs.predict(p_out[:, self.fs._q0: self.fs._q0 + self.k])

    def _target(self, main):
        self.C.active = False
        try:
            return self.T.frame_target(main).float()
        finally:
            self.C.active = True

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        c = len(self.inputs)
        b = state.shape[0]
        nan = np.full(b, np.nan, np.float32)
        self.err_a.append(nan.copy()), self.err_p.append(nan.copy()), self.l0.append(nan.copy()), self.l1.append(nan.copy())
        with torch.inference_mode(False):  # stored inputs are re-run with gradients later: normal tensors
            dt = lambda x: x.detach().clone() if torch.is_tensor(x) else x  # noqa: E731
            cur = ([dt(x) for x in images], [dt(x) for x in img_masks], dt(lang_tokens), dt(lang_masks), dt(state))
        self.C.active = True
        if c >= self.h:
            tgt = self._target(images[0])
            with torch.inference_mode(False):
                tgt = tgt.clone()
            dev = tgt.device
            self.err_a[c - self.h] = self.AF.foresight_error(self.za[c - self.h].to(dev), tgt).cpu().numpy()
            self.err_p[c - self.h] = self.AF.foresight_error(self.zp[c - self.h].to(dev), tgt).cpu().numpy()
            past = self.inputs[c - self.h]

            def loss_fn():
                z = self._pred(past)
                return ((z.float() - tgt) ** 2).mean(dim=(1, 2))

            l0, l1 = self.C.step(loss_fn)
            self.l0[c], self.l1[c] = l0.numpy(), l1.numpy()
            self.inputs[c - self.h] = self.za[c - self.h] = self.zp[c - self.h] = None
        with torch.no_grad():
            self.C.active = False
            try:
                zp = self._pred(cur).detach().float()
            finally:
                self.C.active = True
            out = self.orig_sample(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)
        self.zp.append(zp)
        self.za.append(self.fs.last_pred.detach().float())
        self.inputs.append(cur)
        self.gn.append(self.C.rms().numpy())  # the correction exists from call 0 (created by the first corrected image)
        return out

    def flush(self, chunk):
        if not self.err_a:
            return
        d = os.environ.get("AUGUR_LA_LOGDIR")
        if d:
            Path(d).mkdir(parents=True, exist_ok=True)
            np.savez(f"{d}/c{chunk:04d}.npz", err_a=np.stack(self.err_a), err_p=np.stack(self.err_p),
                     loss0=np.stack(self.l0), loss1=np.stack(self.l1), gnorm=np.stack(self.gn),
                     step=np.arange(len(self.err_a)) * self.n)
        self.reset()


def install(E, policy, ckpt_dir):
    assert os.environ.get("AUGUR_TTT") == "1", "AUGUR_TTT=1 enables test-time self-adaptation"
    assert not os.environ.get("AUGUR_FS_LOG") and not os.environ.get("AUGUR_LOOKAHEAD") and not os.environ.get("AUGUR_DR"), \
        "AUGUR_TTT runs alone (no AUGUR_FS_LOG, AUGUR_LOOKAHEAD or AUGUR_DR)"
    assert getattr(policy.model, "augur", None) is not None, "test-time self-adaptation needs a foresight checkpoint"
    t = TTT(E, policy, ckpt_dir)
    orig = E.rollout
    counter = {"n": 0}

    def rollout(*a, **k):
        import inspect

        import __main__

        env = inspect.signature(orig).bind_partial(*a, **k).arguments.get("env")
        chunk = getattr(__main__, "ENV_CHUNK", {}).get(id(env), 10000 + counter["n"])
        counter["n"] += 1
        t.reset()
        try:
            return orig(*a, **k)
        finally:
            t.flush(chunk)

    E.rollout = rollout
    print(f"[ttt] test-time self-adaptation: target {t.fs.target}-{t.fs.mode}, horizon {H_STEPS} steps = {t.h} calls, "
          f"eta {ETA}, decay {DECAY}, clip {CLIP}", flush=True)
    return t
