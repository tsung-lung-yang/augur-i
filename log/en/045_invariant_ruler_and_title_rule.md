# LOG-045: the invariant imagination as the ruler (exploratory); the Stage-1 title rule

> English version. The Chinese version is `log/045_invariant_ruler_and_title_rule.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-044 (`prereg-v39`, commit 6676ae0)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-044.
  - No result yet:
    - `m_invarrc_t3tt_s0` (its training is running);
    - S5-c, E1, E1-k;
    - every job of LOG-043;
    - `slot2`.
  - The commit command refuses to run if `runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv` or `runs/eval/la2` exists.
- Not changed: every registered prediction, rule and condition.

## 1. Why

- The diagnosis says that under shift the imagined future moves along scene-coding directions (S5), so it is a poor ruler for choosing among candidates.
- The invariance remedies make the imagination less sensitive to appearance; `m_invar` cut that shift by 41% (LOG-037).
- `m_invarrc_t3tt_s0` is a TT policy, so it conditions on its imagination at test time. Its training ends tonight, and the lookahead code of LOG-041 runs on it unchanged.
- The question is whether an appearance-invariant imagination is a better ruler. If it is, the C line, the D line and the reasoning line meet in one idea.

## 2. Jobs (`scripts/make_la2_jobs.py --part inv`)

- **Runs:**
  - `la_inv_n1` (fs:1) and `la_inv_fs4` (fs:4): `m_invarrc_t3tt_s0` at 30k steps, on the pilot's 44 LIBERO-Plus episodes (`--every 10`), with the same candidate noise.
  - Each runs through `la_guard.py`, about 1.5 h in all.
  - They are inserted right after `la_in_fs4`, before `la2_report`. Expected end: about 04:30 on 2026-12-04.
- **Readout `inv-dir`** (`scripts/la2_report.py`): fs4 − n1 on `m_invarrc_t3tt_s0` is ≥ 0 and greater than fs4 − n1 on T3-TT s0 (−2.3).
  - Exploratory, a direction only.
  - It cannot make the paper call any method reasoning (LOG-022).
- **Missing checkpoint:** if `m_invarrc_t3tt_s0` has none, both jobs write a failed marker and the queue moves on.
- **Cost:** the D-line jobs after them start about 1.5 h later.
  - Case 甲: `ttinv1` ends about 21:30 on 2026-12-04; its start check (LOG-044) still passes.
  - Case 乙: d1_gate ends about 22:30, and its closed-loop check about 03:30 on 2026-12-05. That is after the freeze, so it is reported as post-freeze.

## 3. Criterion: "the reasoning line points up"

Fixed before any of the follow-ups has a result, and printed by `la2_report.py`. The reasoning line points up if both hold:
- **Readouts:** at least two of sk-dir, indist-dir and inv-dir hold; or at least one of the three gains reaches +3 episodes net while none is at −3 episodes net or below. The three gains are sk4 − n1, fs4 − n1 in distribution, and fs4 − n1 on the invariant model.
- **Diversity:** candidate diversity (LOG-043) is not "little room to choose".

Why this criterion:
- With 44–48 episodes, a single direction is close to a coin flip.
- Under no effect, "any one direction holds" would occur more than half the time; this criterion cuts that to about a quarter.
- It is still a pilot-level reading, not a test.

## 4. Stage-1 title rule

- Paper name: **SeeAheadVLA**. The internal code name AUGUR stays in the repository and the logs.
- ① means `m_invar` reaches ADVANCED: the two-seed mean is ≥ +3 over the T0 dev mean, and each seed is ≥ +1 (LOG-008 Section 5).
- Applied at the freeze:

| At the freeze | Stage-1 title |
|---|---|
| ① holds | SeeAheadVLA: Toward Foresight That Generalizes and Reasons in World-Modeling VLAs |
| ① does not hold | SeeAheadVLA: Why Test-Time Imagination Hurts Generalization in World-Modeling VLAs, and Whether It Can Help as Reasoning |

- The criterion of Section 3 decides only the abstract's wording on reasoning:
  - if it holds, "preliminary oracle-level signs";
  - if it does not, "a hypothesis with a registered test".
- In either title, the abstract does three things:
  - it opens with the diagnosis (why test-time imagination hurts generalization);
  - it states the gain as preliminary, with its seeds;
  - it states that the reasoning claim requires the registered gate and R1, R4, and R2 or R3 (LOG-022), and that the search stops in the window 2027-01-01 to 2027-01-15 (LOG-038).
- "Toward" states a goal, not a result. No method is called reasoning in the text unless LOG-022's conditions hold.
