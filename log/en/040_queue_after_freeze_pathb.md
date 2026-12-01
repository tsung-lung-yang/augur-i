# LOG-040: in-distribution check of the TT models moves after the freeze; order after the freeze; old jobs held aside; path B direction check registered

> English version. The Chinese version is `log/040_queue_after_freeze_pathb.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-01 (UTC+8)
- Previous: LOG-039 (`prereg-v34`, commit fcd9d7c)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-039, plus:
    - the training progress of `train_t0c_s0`: 55% at 23:10, 1.81 s/step;
    - the list of pending jobs (55);
    - the preview of the slot allocation: m_invarrc_t3tr_s1, m_invar_t3tr_s1, c5_dose_t3tr_s0, c6_horizon_t3tt_s0.
  - No result yet: T0-C, `m_invarrc_t3tt_s0`, E1, slot 1, d1_gate, every path B job.
  - The commit command refuses to run if `runs/eval/pilot2/t0c_s0/plus/results.csv` or `runs/pathb` exists.
- Not changed:
  - every prediction and rule registered before this log, except the order of LOG-029 Section 5 (Section 5 below);
  - the freeze rule (LOG-022);
  - every job before the freeze, except the move in Section 1.

---

## 1. Before the freeze: the in-distribution check of the TT models moves after the freeze

- Training with image augmentation runs at about 1.8 s/step:
  - the GPU runs only this queue (`nvidia-smi`);
  - the laptop GPU is at its 80 W power cap.
- At this speed, the closed-loop on-versus-masked result for d1_gate (LOG-035, LOG-036) and `ttinv1slot` (LOG-034) would end after 2026-12-04 18:00.
- `indist_t2_tt_s0`, `indist_t3_tt_s0`, `indist_t5_tt_s0` and `indist_report` (about 3 h) therefore move to after `pathb_report` (Section 2).
- `e1_run` and `e1_report`, which carry E1-k (LOG-039), now follow `s5_report3` directly.
- Even so, those 2026-12-04 results may end close to the freeze. Whatever ends after it is reported as post-freeze (LOG-035).

## 2. Order after the freeze

After `d1gate_off_report`:

1. **`slot2`**: by the allocation registered for the slots (LOG-033), this is `m_invar_t3tr_s1`, seed 1 of the C-line candidate whose registered appearance prediction held. It is the first job of the method search (LOG-038).
2. `dslot2`: d1_gate seed 1, only if seed 0 scores ≥ +3 over the T0 dev mean (LOG-017); otherwise it records not-run.
3. `indist_m_invar_t3tr_s0`, `indist_m_invarrc_t3tr_s0`, `indist_invar_report` (LOG-034).
4. **Path B direction check** (Section 4): `pathb_basis_t3tt_s0`, `eval_pathb_sk_t3tt_s0`, `eval_pathb_rand_t3tt_s0`, `pathb_report`.
5. `indist_t2_tt_s0`, `indist_t3_tt_s0`, `indist_t5_tt_s0`, `indist_report` (Section 1).
6. The second batch, registered on 2026-12-03 before it runs: path C oracle test, W1, and the first C-line round chosen by E1-k.

## 3. Jobs held aside

The following jobs leave the queue file. Their definitions are kept in `runs/queue/pilot2/deferred.jsonl`. None is deleted. Any of them returns only through a log, before it runs.

| Jobs | Reason |
|---|---|
| `train_m_drift_t3tr_s0`, `eval_m_drift_t3tr_s0` | No diagnosis supports drift yet. Returns if E1 shows that drift predicts the score. |
| `train_m_detach_t3tt_s0`, `eval_m_detach_t3tt_s0` | D-line round-1 candidate. Returns as a search round if a diagnosis supports it. |
| `slot2early`, `t0c1slot`, `cslot1`, `cslot2`, `c4slot1`, `c4slot2`, `o2s1slot`, `o2_report_s1` | Conditional slots with freeze checks. Reached after the freeze, they would record not-run anyway. O2 seed 1 (LOG-029 Section 5, item 4) is held aside; see Section 5. |
| `video_t3_tr_s0`, `video_t3_tt_s0` | Figures only; not needed for Stage 1. |
| `t5slot`, `w_sim`, the 12 `make_w_*` and `eval_w_*` jobs | Weight-space candidates and T5 extras, unrelated to the current evidence. |
| `slot3` | Its items are `c5_dose_t3tr_s0` and `c6_horizon_t3tt_s0` (cause-map tests). They return as search rounds if a diagnosis supports them. |

## 4. Path B direction check: implementation (LOG-027 Section 5, S_k from LOG-037 Section 4)

LOG-027 registered the gate and said the exact implementation would be registered when written, before it runs. It is:

- **Model:** T3-TT s0 (`runs/train/pilot/t3_tt_s0`, 30k steps).
- **S_k:**
  - computed as in S4k (`s4_projection.py --basis jac`): 256 rows × 4 VJP probes;
  - the top-10 right singular directions of the action Jacobian with respect to the imagined future;
  - saved to `runs/pathb/t3_tt_s0/basis.npy`.
- **Shift:**
  - at every call of the action expert, each sample's imagined future is moved by the same norm s along a unit direction drawn per sample from a dedicated generator (seed 20261205);
  - **sk** condition: the direction is a Gaussian combination of the S_k rows, normalised;
  - **rand** condition: a uniform random unit direction of the whole space.
  - Hook: `AUGUR_ZDIR`, `AUGUR_ZDIR_SIZE`, `AUGUR_ZDIR_MODE` in `augur_foresight.py`. It is off unless set. It is analysis only.
- **Size s:**
  - fixed offline before either closed-loop run (`s4_projection.py --calib`);
  - it is the size at which the sk shift raises the mean offline action MSE (256 validation rows, clean images) by 5%;
  - it is read by log–log interpolation over a grid of 0.001 to 2.048 times the mean norm of the imagined future;
  - it is written to `runs/pathb/t3_tt_s0/calib.json`.
- **Closed loop:** the dev list, batch 8, the same plan as every dev evaluation.
- **Gate (LOG-027 Section 5, unchanged):** path B's training methods go ahead only if Plus(rand) − Plus(sk) ≥ 3. `pathb_report.py` also reports a paired bootstrap interval and both conditions against the unshifted T3-TT s0, descriptively.
- **Check of the change:** with the new options off, `s4_projection.py` gives byte-identical S4 and S4k outputs on test data.

## 5. Order of the first checks after the freeze (replaces LOG-029 Section 5)

- LOG-029 Section 5 ordered the first week as: path C oracle test → path B direction check → W1 → O2 seed 1.
- The order is now: seed 1 of `m_invar` (LOG-038) → path B direction check → the second batch (path C oracle test, W1, the first C-line round).
- O2 seed 1 is held aside (Section 3).
- Reason:
  - the method search of LOG-038 starts with the one candidate whose registered appearance prediction held;
  - the path B check is the only one of these already written;
  - the oracle test and W1 are written and registered on 2026-12-03.
- A2 stays gated on W1 (LOG-029).

## 6. Granularity of predictions for new methods

For every method registered in the search (LOG-038), predictions are registered at the family level only: appearance, geometric, overall. Single-axis patterns are reported descriptively.

Reason: a single-axis difference on 60 episodes has a 95% interval of about ±15 points (LOG-039 Section 1), too wide to test a single-axis prediction.
