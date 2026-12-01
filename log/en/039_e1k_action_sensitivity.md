# LOG-039: invarrc result; E1 extended to test whether appearance robustness follows action-space, not feature-space, invariance (E1-k)

> English version. The Chinese version is `log/039_e1k_action_sensitivity.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-01 (UTC+8)
- Previous: LOG-038 (`prereg-v33`, commit e6ffb49)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-038; the dev result of `m_invarrc_t3tr_s0` and its S5-b; the family breakdown of `m_invar_t3tr_s0` and `m_invarrc_t3tr_s0` against their starting model T3-TR s0 (Section 1).
  - No result yet: T0-C, `m_invarrc_t3tt_s0`, slot 1, d1_gate, indist, E1.
  - **No E1 value (fsens, asens, drift) has been computed for any model.**
  - The commit command refuses to run if `runs/eval/pilot2/t0c_s0/plus/results.csv`, `runs/e1/done` or any `runs/e1/*.npz` exists.
- Not changed: no job is added, removed or reordered. `e1_run` and `e1_report` are the same jobs; the registered E1 (LOG-010 Section 4) and its output are unchanged.

---

## 1. invarrc result and the registered predictions (dev, seed 0)

| | `m_invar_t3tr_s0` | `m_invarrc_t3tr_s0` |
|---|---|---|
| Plus | 35.7 | 36.7 |
| vs T0 mean | +6.0 | +6.9 |
| vs T3-TR s0 | +2.4 | +3.3 |
| Appearance family vs T3-TR s0 | +3.3 | +0.4 |
| Geometric family vs T3-TR s0 | −2.5 | +4.2 |
| Per axis vs T3-TR s0 (n = 60 each) | Backgr +3, Camera +7, Lang +8, Light −2, Layout −3, Init −2, Noise +5 | Backgr −10, Camera 0, Lang +13, Light +13, Layout +5, Init +3, Noise −2 |
| S5-b shift vs T3-TR s0 | jitter view −41% | RandConv view −81% (jitter −54%, noise −65%) |

Registered predictions (LOG-008 Section 6-2):
- `m_invar`: appearance ≥ +3 over T3-TR s0 **holds** (+3.3); "mainly background and lighting" **not shown** (camera and noise carry it); geometric within ±2 **not shown** (−2.5); overall ≥ +2 over T0 **holds** (+6.0).
- `m_invarrc`: background ≥ +5 **not shown** (−10); appearance ≥ +3 **not shown** (+0.4); geometric within ±2 **not shown** (+4.2).
- Screening (LOG-008 Section 5) is against the T0 mean, so both trigger seed 1. Slot 1 follows its registered rule (best first) and is not changed after this result.
- Noise: a single-axis difference on 60 paired episodes has a 95% interval of roughly ±15 points; the appearance family (240 episodes) roughly ±8.

## 2. Hypothesis (formed after Section 1, before any E1 value)

`m_invarrc` reduced the appearance-induced feature shift far more than `m_invar`, yet gained less on the appearance family. S4k (LOG-037) showed that, for the imagination, the harm runs through a small action-sensitive subspace rather than through the total shift.

**Hypothesis E1-k.** Appearance robustness follows invariance in the directions the action expert reads, not total feature invariance.

To first order, E1's **asens** (action-chunk MSE between an image and its appearance view) is the squared shift of the features weighted by the action Jacobian, ‖J Δf‖². **fsens** (1 − cosine of the pooled features) is the total feature shift. E1 already computes both for the 24 stage-1 models, so the hypothesis is tested by extending E1 rather than by new gradient code. A subspace decomposition on the VLM hidden states (the analogue of S4k for TR models) is deferred to the method search after 2026-12-05 (LOG-038), as exploratory.

## 3. Extension (`scripts/e1_drift.py`)

- Three dev-only models get the same E1 measures: `m_invar_t3tr_s0`, `m_invarrc_t3tr_s0`, `t0c_s0` (`runs/train/pilot2/<name>`, 30k steps). About 15 extra minutes of GPU time inside `e1_run`. A missing checkpoint is skipped and reported, as for the 24 models.
- The registered E1 output is printed first and is unchanged (byte-identical on test data). The E1-k readouts follow it.

## 4. Predictions (registered now)

- **k1** (24 stage-1 models, held-out appearance family, LOG-007): Spearman(asens, appearance) is more negative than Spearman(fsens, appearance). The bootstrap over models of the difference is reported, descriptive.
- **k2** (every model with a dev-list result and E1 values; exploratory, small n): the same ordering on the dev appearance family.
- **k3** (one seed each): asens(`m_invarrc`) / asens(`m_invar`) > fsens(`m_invarrc`) / fsens(`m_invar`), i.e. RandConv's larger feature invariance shrinks once measured in action space. Descriptive: whether asens(`m_invarrc`) ≥ asens(`m_invar`). Per-view values and the starting model T3-TR s0 are printed.

## 5. Use

- If k1 and k3 hold: the first C-line method of the search after 2026-12-05 weights the invariance loss by action sensitivity. It is registered as a version before it trains (LOG-038 Section 3).
- If they do not hold: reported as such; the action-sensitivity account of the C-line gains is not supported at this level, and the search does not build on it.
- E1-k is exploratory for the paper; it is not a confirmatory test.
