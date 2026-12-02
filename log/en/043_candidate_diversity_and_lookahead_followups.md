# LOG-043: candidate diversity and two lookahead follow-ups; the freeze moves to 2026-12-05 03:00

> English version. The Chinese version is `log/043_candidate_diversity_and_lookahead_followups.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-042
- Status statement. At the commit of this log:
  - Seen:
    - everything listed in LOG-042;
    - T0-C seed 0 (Plus 27.4, −2.4 vs the T0 mean);
    - the whole lookahead pilot (LOG-041/042): n1 31.8, fs2 31.8, fs4 29.5, med4 29.5, plain 29.5 on 44 common episodes; every direction "not"; fs4 − n1 −2.3 [90% −13.6, +9.1]; by family appearance 0.0, geometric −8.3, language 0; fs4 and med4 differ in outcome on 4 of 44 episodes;
    - `m_invar_t3tr_s0` (Plus 35.7, +6.0 vs the T0 mean).
  - No result yet: anything of this log (`runs/cand_div`, `runs/eval/la2`), `m_invarrc_t3tt_s0`, S5-c, E1 and E1-k.
  - The commit command refuses to run if `runs/cand_div` or `runs/eval/la2` exists.
- Not changed: every registered prediction and rule except the freeze time (Section 0); the order of the jobs already in the queue.

## 0. The freeze moves to 2026-12-05 03:00

- The Stage-1 freeze moves from 2026-12-04 18:00 to **2026-12-05 03:00**. Results that end before 03:00 enter the Stage-1 paper as pre-freeze results; this includes `m_invar` seed 1 and the follow-ups of Section 3.
- Reason: the follow-ups below (about 3 h, plus path B's S_k basis, about 1 h) would otherwise end after the freeze. The author accepts the shorter time for writing (03:00 to the submission, 2026-12-05 noon, latest 19:59).
- **Start decisions do not change.** Every deadline that decides whether a conditional job starts keeps 2026-12-04 18:00: `cline_extra.py`, `dline_extra.py`, `o2s1_slot.sh` and the lookahead pilot's `la_guard.py`. So no job runs or is skipped because of this move.
- Everything that refers to the freeze record moves with it: the freeze record itself, the path rule of LOG-022 (applied at the freeze), and the start of the search of LOG-038.
- Results that end after 03:00 are reported as post-freeze (LOG-035).

## 1. Why

- The pilot found no selection effect. That null result has two readings, and the paper must say which one holds:
  - **(a) Little to choose from.** The policy's 4 candidates are nearly the same, so any scorer picks about the same chunk. The null result then says little about the imagination.
  - **(b) Room to choose, but the imagination does not find the better candidate.** This reading supports the diagnosis: under shift the imagined future is corrupted, so it is a poor ruler.
- Under (b), a better ruler might make selection useful. Two follow-ups test candidate rulers:
  - scoring only inside the action-sensitive subspace S_k;
  - the same selection in distribution, where the imagination is accurate.

## 2. Before the freeze: candidate diversity (`scripts/cand_div.py`; registered)

**Design.**
- Input: 256 demonstration rows of the 1-in-50 LOG-005 validation episodes (seed 20261207).
  - Clean input, plus the three appearance views of E1 (jitter, randconv, noise), built with the same generators as `e1_drift.py`.
- Candidates: per row, N = 4 chunks from independent noise, as the lookahead samples them.
- Measures: first H = 10 steps (the lookahead horizon), normalised action space, 7 dims.
  - **err_k**: MSE between candidate k and the demonstration.
  - **D** (primary): mean pairwise MSE between candidates, divided by mean err_k. For candidates μ + ε, with noise variance s² and bias b² to the demonstration, D = 2s² / (b² + s²), which lies in [0, 2).
  - **G** (descriptive): the gain of a perfect chooser, 1 − mean(min_k err_k) / mean(mean_k err_k).
    - G was the first choice for the primary measure. It was dropped before registration: on synthetic data, G stays near 0.17 for N = 4 even when the candidates are pure, large noise, because err_k averages 70 numbers and concentrates.
  - **B** (descriptive): within-observation spread divided by the spread across observations (candidate 0 against candidate 0 of a random other row).
  - **grip** (descriptive): fraction of rows whose candidates disagree on the gripper's raw sign in the first 10 steps.
- Models: T3-TT s0 (primary: the lookahead policy). T0 s0 and `m_invar_t3tr_s0` are descriptive.

**Rule.** Primary measure: D of T3-TT s0, mean over the three appearance views, with a 90% bootstrap over rows.

| D | Reading | What Stage-1 says |
|---|---|---|
| < 0.10 (candidate noise under about 5% of the error) | little room to choose | The candidates hardly differ, so selection had little to choose from. The null result is uninformative about the imagination. Path C must first diversify candidates. |
| ≥ 0.50 (candidate noise at least 25% of the error) | room to choose | There was room to choose, yet selection by imagination did no better than random. This is consistent with a corrupted imagined future. |
| otherwise | intermediate | Both readings are reported; no claim. |

**Registered prediction: D < 0.50.**
- Basis: fs2 equals n1, and fs4 and med4 differ in outcome on only 4 of 44 episodes. Both hint at low effective diversity.

**Limits, written in advance.**
- Spread in action space is not spread in outcomes: different chunks can reach the same state.
- The demonstration is one of many correct ways, so err_k mixes bias with legitimate variation.
- The frames are in-distribution frames with synthetic appearance views, not LIBERO-Plus scenes.

**Jobs.**
- `cand_div_run` (guarded: starts only before 2026-12-04 23:00, never blocks the queue; about 10–30 min of GPU) and `cand_div_report`.
- Both are inserted right after `e1_report`. Expected result: 2026-12-03 morning.

## 3. Lookahead follow-ups (exploratory; directions only)

**New mode `sk` (`scripts/lookahead.py`).**
- It works like `fs`, except the score keeps only S_k.
- z_hat and the outcome's target are normalised per token, as the cosine distance does, and flattened.
- The score is the squared norm of their difference projected on the rows of S_k (`runs/pathb/t3_tt_s0/basis.npy`, from path B's basis job).
- With the identity basis, this score is 2K times the registered foresight error, so `sk` differs from `fs` only by the subspace.
- The basis was computed on raw z_hat, and the score uses token-normalised vectors. The directions carry over exactly only if token norms are nearly constant; this was not checked and is an approximation.

**Readouts (`scripts/la2_report.py`).**

| Readout | Runs | Same direction if | What the diagnosis expects |
|---|---|---|---|
| sk-dir | `la_sk4_t3tt_s0`: LIBERO-Plus, the pilot's 44 episodes and candidate noise, compared with the pilot's n1 and fs4 | sk4 − n1 > 0 and sk4 − n1 > fs4 − n1 | same direction: the action-relevant part of the imagination is a better ruler |
| indist-dir | `la_in_n1`, `la_in_fs4`: vanilla LIBERO dev, 12 tasks × 4 initial states = 48 episodes | (fs4 − n1) in distribution > (fs4 − n1) on LIBERO-Plus | same direction: selection helps where the imagination is accurate |

- With 44–48 episodes, a 90% interval is about ±12–15 points. "Not" is therefore not evidence against the diagnosis.
- In distribution, T3-TT s0 may be near its ceiling.
- No result here can make the paper call any method reasoning. That still needs the registered oracle gate (LOG-022 Section 2-4) and R1–R4.

**Timing.**

| Jobs | When | Inserted | Purpose | Approx. time |
|---|---|---|---|---|
| `la_in_smoke` (vanilla, fs:2), `la_sk_smoke` (Plus, sk:2 with a random 10-dim basis) | 2026-12-03 morning | after `cand_div_report` | a fault shows early and can be fixed | ~15 min |
| `la_sk4_t3tt_s0`, `la_in_n1`, `la_in_fs4`, `la2_report` | right after the S_k basis of path B (`pathb_basis_t3tt_s0`), which follows `m_invar` seed 1 | after `pathb_basis_t3tt_s0` | the two follow-ups | ~3 h |

- Expected end: about 21:00 on 2026-12-04, six hours before the new freeze (Section 0).
- `m_invar` seed 1 stays ahead of them: if training runs late, the less important follow-ups absorb the delay.
- Path B's registered closed-loop check (`eval_pathb_sk/rand`, about 8 h) still follows them and will end after the freeze.

## 4. Files

- New:
  - `scripts/cand_div.py`, `scripts/make_cdiv_jobs.py`;
  - `scripts/la2_report.py`, `scripts/make_la2_jobs.py`.
- Changed: `scripts/lookahead.py`, which adds mode `sk` and `AUGUR_LA_BASIS`. Modes `fs` and `med` are unchanged.
