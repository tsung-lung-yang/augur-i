# LOG-046: two cells of the reasoning-line map before the freeze; the freeze moves to 2026-12-05 06:00

> English version. The Chinese version is `log/046_reasoning_map_and_freeze_0600.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-045 (`prereg-v40`, commit f294b9b)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-045.
  - No result yet: `m_invarrc_t3tt_s0` (its training is running), S5-c, E1, E1-k, every job of LOG-043 and LOG-045, and `slot2`.
  - The commit command refuses to run if `runs/cand_div`, `runs/eval/la2` or `runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv` exists.
- Not changed: every registered prediction and rule, except the criterion of LOG-045 Section 3 (Section 2 below) and the freeze time (Section 3 below).

## 1. Why: the reasoning line had no map

- The generalization line began with a map: 24 models on the seven LIBERO-Plus axes. The reasoning line began directly with a pilot.
- The cells already run or queued cover:
  - N = 1, 2 and 4;
  - four rulers: the full imagination, typicality, S_k, and the invariant model;
  - LIBERO-Plus and vanilla LIBERO;
  - a per-family split.
- Two cells are missing before the freeze:
  - **A. The ceiling.** How much could any selection among 4 candidates gain? If the ceiling is low, no ruler can help. If it is high and the rulers do not reach it, the ruler is the problem.
  - **B. More candidates.** The Planning Limits of Latent World Models (2026) found selection gains peaking at about 16 candidates; we tried at most 4.
- Two more cells (lookahead horizon 5 and 20; T2-TT and T5-TT as rulers) are registered later, in the second batch, to run after the freeze.

## 2. Jobs and readouts (`scripts/make_la2_jobs.py --part map`)

**A: `la_p4_s1`, `la_p4_s2`, `la_p4_s3`.**
- T3-TT s0, fs:1, on the pilot's 44 LIBERO-Plus episodes (`--every 10`), with noise seeds 20261207, 20261208 and 20261209 (new env `AUGUR_LA_SEED` in `scripts/lookahead.py`; the default stays 20261206).
- With the pilot's `la_n1`, the report gives:
  - pass@1: mean success of the four runs;
  - pass@4: the share of episodes that at least one run solves.
- pass@4 − pass@1 is the room for any whole-episode choice among 4. It is descriptive, not a direction.
- About 0.9 h.

**B: `la_fs8`.**
- fs:8 on the same episodes, about 2.5 h.
- Skipped (marker "not-run") if the primary line of the candidate-diversity report reads "little room to choose" (`la_guard.py --skip-if`, new).
- Readout **n8-dir**: fs8 − n1 > 0 and fs8 − n1 > fs4 − n1.

**Placement.** Both are inserted right after `la_inv_fs4`, before `la2_report`. Expected end: about 08:00 on 2026-12-04 (about 05:30 if B is skipped).

**The criterion of LOG-045 Section 3 is amended, before any of its readouts exists.** The reasoning line points up if both hold:
- **Readouts:** at least two of the available readouts (sk-dir, indist-dir, inv-dir, n8-dir) hold; or one of their gains reaches +3 episodes net while none is at −3 episodes net or below.
- **Diversity:** candidate diversity is not "little room to choose".

Why "two of the available" rather than "two of three":
- With four readouts, any single one is close to a coin flip under no effect.
- Two of four keeps the chance of a false "points up" near that of the original rule.

**What it decides.** As before, this criterion decides only the abstract's wording on reasoning. The title rule of LOG-045 Section 4 depends only on `m_invar` seed 1 and does not change.

## 3. The freeze moves to 2026-12-05 06:00

- The 3.4 h of Section 2 delay the D-line jobs that follow:
  - case 甲: `ttinv1` ends about 01:00 on 2026-12-05;
  - case 乙: d1_gate ends about 02:00 and its checks about 03:00, while the closed-loop check ends about 07:00.
- With the freeze at 03:00, the result of d1_gate would sit on the edge of the freeze. At 06:00 it has a margin of about 4 h.
- So the Stage-1 freeze moves from 2026-12-05 03:00 to **2026-12-05 06:00**.
- Everything that refers to the freeze record moves with it, as in LOG-043 Section 0: the freeze record, the path rule of LOG-022, and the start of the search of LOG-038.
- **Start decisions do not change.** `ttinv1slot` keeps its check against 2026-12-05 03:00 (LOG-044). With the order above it reaches the check at about 08:00 on 2026-12-04, with 19 h left against the 17 h it needs. No other start check changes.
- **Writing.** The Stage-1 text is written from 06:00, from the structure draft that already exists. The target is submission by 15:00 on 2026-12-05; the deadline is 19:59 (2026-12-04 AoE).
