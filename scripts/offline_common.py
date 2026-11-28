"""Shared pieces for the offline analyses of LOG-010 (o1_test.py, e1_drift.py).

load(ckpt)        evaluation checkpoint (merged LoRA) as lerobot-eval loads it, plus its
                  foresight module (augur_foresight.load_for_eval) and the dataset preprocessor
demo_rows(...)    demonstration rows of the 1-in-50 LOG-005 validation episodes (episode % 50 == 0;
                  held out from foresight pretraining, but seen in policy fine-tuning)
make_batch(...)   dataset rows -> preprocessed model batch (+ normalised action chunk and its mask)
prefix_features   final VLM-layer prefix hidden states, mean over valid prefix tokens; foresight
                  query tokens excluded (the prefix never attends to them, so this equals the
                  prefix of the same weights without queries)
actions(...)      sample_actions with a fixed noise per row (normalised action chunk, 7 dims)
"""
import numpy as np
import torch

CAM, CAM2, STATE = "observation.images.image", "observation.images.image2", "observation.state"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def dataset(repo="lerobot/libero", chunk=50):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo)
    return LeRobotDataset(repo, delta_timestamps={"action": [i / meta.fps for i in range(chunk)]})


def episode_of_row(ds):
    e = ds.meta.episodes
    fr, to = np.asarray(e["dataset_from_index"]), np.asarray(e["dataset_to_index"])
    out = np.repeat(np.arange(len(fr)), to - fr)
    assert len(out) == len(ds)
    return out


def suite_of_task():
    """instruction (lower case) -> suite, from the official LIBERO benchmark."""
    from libero.libero import benchmark

    d = benchmark.get_benchmark_dict()
    m = {}
    for s in SUITES:
        b = d[s]()
        for i in range(b.n_tasks):
            k = b.get_task(i).language.strip().lower()
            m[k] = s if k not in m else m[k] + "|" + s
    return m


def demo_rows(ds, n, seed, valid=None):
    ep = episode_of_row(ds)
    ok = ep % 50 == 0
    if valid is not None:
        ok &= valid
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(n, len(idx)), replace=False)), ep


def load(ckpt, ds):
    import augur_foresight as AF
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    pol = SmolVLAPolicy.from_pretrained(ckpt).to(dev).eval()
    fs = AF.load_for_eval(pol, ckpt)
    pre, _ = make_pre_post_processors(policy_cfg=pol.config, dataset_stats=ds.meta.stats)
    return pol, fs, pre


def raw_items(ds, rows):
    its = [ds[int(r)] for r in rows]
    return {CAM: torch.stack([x[CAM] for x in its]).float(), CAM2: torch.stack([x[CAM2] for x in its]).float(),
            STATE: torch.stack([x[STATE] for x in its]).float(), "task": [x["task"] for x in its],
            "action": torch.stack([x["action"] for x in its]).float(),
            "action_is_pad": torch.stack([x["action_is_pad"] for x in its]).bool()}


def make_batch(pre, raw, view=None):
    """view: optional function applied to both camera images ([0, 1], (B, 3, H, W))."""
    x = {CAM: raw[CAM].clone(), CAM2: raw[CAM2].clone(), STATE: raw[STATE].clone(), "task": list(raw["task"]),
         "action": raw["action"].clone()}
    if view is not None:
        x[CAM], x[CAM2] = view(x[CAM]), view(x[CAM2])
    y = pre(x)
    y["action_is_pad"] = raw["action_is_pad"].to(dev)
    return y


def model_inputs(pol, y):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, img_masks = pol.prepare_images(y)
    return images, img_masks, y[OBS_LANGUAGE_TOKENS], y[OBS_LANGUAGE_ATTENTION_MASK], pol.prepare_state(y)


@torch.no_grad()
def prefix_features(pol, y):
    import lerobot.policies.smolvla.modeling_smolvla as M

    m = pol.model
    images, img_masks, lt, lm, state = model_inputs(pol, y)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        pe, pp, pa = m.embed_prefix(images, img_masks, lt, lm, state=state)
        fs = getattr(m, "augur", None)
        n = fs._q0 if fs is not None and fs._q0 is not None else pe.shape[1]
        att2d = M.make_att_2d_masks(pp, pa)
        pos = torch.cumsum(pp, dim=1) - 1
        outs, _ = m.vlm_with_expert.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                            inputs_embeds=[pe, None], use_cache=True)  # prefix-only: cache-filling path (see pretrain_foresight.py)
    h = outs[0][:, :n].float()
    w = pp[:, :n].float()
    return (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)


def fixed_noise(pol, rows):
    c = pol.config
    out = []
    for r in rows:
        g = torch.Generator().manual_seed(int(r) * 7919 + 17)
        out.append(torch.randn(c.chunk_size, c.max_action_dim, generator=g))
    return torch.stack(out).to(dev)


@torch.no_grad()
def actions(pol, y, noise):
    images, img_masks, lt, lm, state = model_inputs(pol, y)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        a = pol.model.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
    return a[..., :7].float()


def action_mse(pred, y, first=None):
    """Per-row MSE in normalised action space over non-padded steps (first `first` steps if set)."""
    tgt = y["action"].float()[..., :7]
    mask = (~y["action_is_pad"]).float()
    if first:
        pred, tgt, mask = pred[:, :first], tgt[:, :first], mask[:, :first]
    se = ((pred - tgt) ** 2).mean(-1)
    return ((se * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
