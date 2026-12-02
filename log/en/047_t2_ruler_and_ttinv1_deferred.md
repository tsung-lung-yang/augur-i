# LOG-047: the T2-TT imagination as a fifth ruler before the freeze; `ttinv1slot` deferred

> English version. The Chinese version is `log/047_t2_ruler_and_ttinv1_deferred.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-046 (`prereg-v41`, commit 29dfa5b)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-046, plus the training progress of `m_invarrc_t3tt_s0` (86% at 22:13, normal).
  - No result yet: `m_invarrc_t3tt_s0` (not evaluated), S5-c, E1, E1-k, every job of LOG-043, LOG-045 and LOG-046, and `slot2`.
  - The commit command refuses to run if `runs/cand_div`, `runs/eval/la2`, `runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv` or `runs/pilot2/cslots/ttinv1.done` exists.
- Not changed: every registered prediction and rule, except the criterion of LOG-045 Section 3 (Section 2) and the place of `ttinv1slot` (Section 3). The freeze stays at 2026-12-05 06:00 (LOG-046).

## 1. Which further map cells can run before the freeze

Two further cells were proposed for the reasoning-line map: the lookahead horizon, and the kind of imagination used as the ruler.

- **Horizon: not before the freeze, and not in the form first proposed.** The imagination predicts the frame 1 s ahead (10 actions; LOG-010), so the lookahead compares each candidate's outcome after 10 steps with that prediction. Scoring the outcome after 5 or 20 steps against a 1-s prediction would compare two different times. A valid horizon cell needs a policy trained with another foresight horizon (`c6_horizon_t3tt_s0`, not yet trained). It is registered after the freeze.
- **Imagination kind: T2 before the freeze, T5 after it.**
  - **T2-TT** imagines DINOv2 features of the future frame. Its target is computed from a single frame, exactly as for T3 (`fs_targets.Targets.frame_target`), so the lookahead code runs on it unchanged.
  - **T5-TT** imagines optical flow from the current frame to the future one. Its target needs two frames, which the lookahead does not compute yet. It is registered after the freeze, with that code.

## 2. Jobs and readout (`scripts/make_la2_jobs.py --part t2smoke` and `--part t2`)

**Jobs.**
- `la_t2_smoke`: T2-TT s0, fs:2, first 2 rows of libero_spatial. Inserted right after `la_sk_smoke` (2026-12-03 morning, about 10 min), so a fault, for example in loading DINOv2, shows early.
- `la_t2_n1` (fs:1) and `la_t2_fs4` (fs:4): T2-TT s0 (`runs/train/stage1/t2_tt_s0`, 30k steps) on the pilot's 44 LIBERO-Plus episodes (`--every 10`), with the same candidate noise. About 1.5 h together.
  - Inserted right after `la_fs8`, before `la2_report`.
  - Expected end: about 09:30 on 2026-12-04.
- All run through `la_guard.py`.

**Readout t2-dir.** fs4 − n1 on T2-TT is ≥ 0 and greater than fs4 − n1 on T3-TT (−2.3). Exploratory, a direction only.

**The criterion is amended again, before any of its readouts exists.** The reasoning line points up if both hold:
- **Readouts:** at least half of the available readouts (sk-dir, indist-dir, inv-dir, n8-dir, t2-dir), rounded up and never fewer than two, hold. Or one of their gains reaches +3 episodes net while none is at −3 episodes net or below.
- **Diversity:** candidate diversity is not "little room to choose".

With five readouts the bar becomes three. This keeps a false "points up" from growing with the number of readouts.

**What it decides.** The criterion still decides only the abstract's wording on reasoning. The title rule (LOG-045 Section 4) is unchanged.

## 3. `ttinv1slot` is deferred to after the freeze

**What moves.** The 1.5 h above would push the D-line jobs past the freeze in case 甲. So `ttinv1slot` moves from the queue to `runs/queue/pilot2/deferred.jsonl`.
- `ttinv1slot` is the second seed of `m_invarrc_t3tt`, and runs only if its seed 0 meets the registered condition (LOG-034).
- A Stage-1 paper can report a method with one seed and its registered confirmation.
- If the condition holds, a later log brings `ttinv1slot` back after the freeze, with a deadline set then.
- The decision is made before `m_invarrc_t3tt_s0` has a result, and does not depend on it.

**Effect.** In both cases d1_gate now runs before the freeze:

| Job | Expected end |
|---|---|
| `dslot1` (d1_gate seed 0) | about 03:00 on 2026-12-05 |
| its offline checks | about 04:00 |
| its closed-loop check | about 08:00 (after the freeze, reported as post-freeze) |

- Before this log, d1_gate came before the freeze only in case 乙. In case 甲 it now comes before the freeze too, in place of the second seed of `m_invarrc_t3tt`.
- No other job and no start rule changes.
