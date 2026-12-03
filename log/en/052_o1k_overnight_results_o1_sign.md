# LOG-052: overnight results (m_invar seed 1, candidate diversity, L1–L3), a correction of the O1 sign in my summaries, and O1-k

> English version. The Chinese version is `log/052_o1k_overnight_results_o1_sign.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-051 (`prereg-v46`, commit 6bc1692)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-051; `m_invar_t3tr_s1` (dev); the candidate-diversity report; the L1–L3 report; the lookahead jobs that finished overnight (their markers only, not their scores).
  - Not seen, because none exists: any lookahead readout report (`runs/eval/la2/report.txt`), the ruler choice, d1_gate, any O1-k result.
  - The commit command refuses to run if `runs/o1k` or `runs/eval/la2/report.txt` exists.
- Not changed: every earlier prediction, criterion and rule, including the freeze times (06:00, or 07:30 under LOG-051 Section 3) and the LOG-048 criterion.

## 1. Results against the registered rules

**m_invar seed 1 (LOG-045 Section 4, title rule).**
- `m_invar_t3tr_s1`: Plus dev 33.1, +3.3 over T0, +1.4 over its start (T3-TR s1), appearance +3.6, geometric +3.6.
- With seed 0 (+6.0): mean +4.6, each seed ≥ +1 → **ADVANCED** (tier 2).
- The title rule therefore selects title A: "SeeAheadVLA: Toward Foresight That Generalizes and Reasons in World-Modeling VLAs".
- Reported as found: the gain over the start is +2.4 and +1.4. Part of the +4.6 over T0 comes from training-only foresight (T3-TR) itself. Per-category differences between the seeds (camera +11 vs −4) are treated as seed noise and are descriptive only.
- The evaluation ended about 70 minutes later than planned. One cause was a laptop power fault on 2026-12-03 from about 19:05 to 19:38: the charger was not seated, and the GPU ran at P8, 210 MHz. The rest came from a slower evaluation than estimated. Every later job moves by about 70 minutes. d1_gate now ends after the freeze in every case and is reported as a post-freeze result (LOG-049).

**Candidate diversity (LOG-043).** For T3-TT s0, D over the appearance views is 0.681 [90% bootstrap 0.639, 0.725]. The registered prediction D < 0.5 does **not hold**. The candidates differ, so the pilot's null result reads as "there is room to choose, but the ruler did not pick well". N = 8 runs as registered.

**L1–L3 (LOG-050).**
- **L1-a holds:** the imagination-path harm of `m_invarrc_t3tt_s0` is 64% lower than T3-TT s0's (mean over the views +0.0050 → +0.0018).
- **L1-b holds:** the total harm is not lower (+0.0127 → +0.0151).
- The direct (image) path roughly doubles (+0.0057 → +0.0116).
- Reading (one seed, exploratory): the harm of T3-TT goes through both paths. When the imagination is made invariant, the direct path makes up the difference.
- By the rule of LOG-050 Section 3, the C-line seed-0 method of batch 3 uses invariance in action space.
- **L2 is not computable.** Its premise, that the true future lowers T3-TT's error, is false (Section 2).
- **L3:** the within-group difference is −0.64 [90% bootstrap −1.09, +0.02]. The direction holds, and the interval includes 0 (descriptive).

## 2. Correction: the sign of O1 in my summaries

- LOG-016 reports correctly that the true future raises the full-chunk action MSE, by 8.5%, 9.0% and 7.0% for T2, T3 and T5.
- From 2026-12-03, my summaries outside the logs gave this as "lowers the error by about 9%, short of the 10% threshold". These were the working draft and a status PDF.
- The drafts are corrected: the true future raises the error by about 9%, and the registered "lowers by ≥ 10%" does not hold.
- L2 (LOG-050) was registered on the wrong premise. Its own rule reports it as not computable, and no rule changes because of this.
- No log before this one is affected.
- LOG-049 also contains a wrong sentence: it says it is unknown why `e1_run` did not fail offline. The reason is known: since 2026-11-29 it runs online.

## 3. O1-k (`scripts/o1k.py`): is the true-future harm in S_k?

**Motivation (seen results, so exploratory).**
- S4k: the appearance-induced harm concentrates in S_k.
- O1: the true future raises the error.
- If the true-future harm also concentrates in S_k, both deviations act through the same about 10 directions. "Both" means the appearance shift and the gap between a correct future and the policy's own imagination.

**Method.** T3-TT s0, with the same 2,048 validation rows, fixed noise and conditions as O1.
- Let u = true − own.
- Split u into its projection on the stored S_k of T3-TT s0 (`runs/pathb/t3_tt_s0/basis.npy`, made by `pathb_basis_t3tt_s0` as in S4k) and the rest.
- Replace the imagination by own + u (= O1's true), own + u_sk and own + u_rest.
- Harm = mean action MSE minus own's.

**Registered predictions** (one model, one seed):
- **(O1k-a)** H_sk ≥ 0.5 × H_true, while S_k holds ≤ 20% of ||u||².
- **(O1k-b)** harm per unit squared shift, S_k over the rest, is ≥ 5.

**Descriptive.** The harm of u_sk per action group: position, rotation, gripper.

**Reading.**
- If both hold, the paper may state that the action expert responds to about 10 directions of its imagination, and that both kinds of deviation hurt through them.
- If they do not hold, the true-future harm acts through another route, and the paper keeps the two results separate.

**Queue.** `o1k_t3tt_s0` (about 10 min, no training) and `o1k_report` run right after `la_fs8`. This uses the LOG-050 rule for cheap investigations. They delay the lookahead readouts and d1_gate by about 10 minutes. `la_guard.py` stops the job from starting after 2026-12-05 05:00, and it never blocks the queue.
