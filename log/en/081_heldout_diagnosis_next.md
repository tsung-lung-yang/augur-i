# LOG-081: held-out diagnosis, the existing masked run of d1_gate, no `dgen` line, next runs

> English version. The Chinese version is `log/081_heldout_diagnosis_next.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-12 (UTC+8). Previous: LOG-080 (`prereg-v76`).
- Decisions in Sections 3–6 were made by Claude on the author's delegation (2026-12-12 19:11, "你幫我做決定"). They were made before any result of the runs in Section 4; the commit command checks that `runs/x81` has no results.

## 1. Results read on 2026-12-12 (`ho_report.txt` 13:11, `ho_diag.txt` 19:06)

| | dev gain vs T0 | held-out gain vs T0 | DX-1 (drop, z) | DX-2 (per-axis Spearman) | DX-3 (dev halves) |
|---|---|---|---|---|---|
| T3-TR | +3.6 (1 seed) | −0.2 (3) | +3.7, z +1.63: noise | +0.14 | +2.2 / +4.7: consistent |
| T3-TT | −3.3 (1) | −1.1 (3) | −2.3, z −0.98: noise | −0.29 | −5.9 / −0.7: consistent |
| m_invar | +2.7 (4) | +1.5 (1) | +1.2, z +0.55: noise | −0.46 | **−0.5 / +6.0: concentrated in one half** |
| d1_gate | +3.3 (2) | **+3.9 (1)** | −0.5, z −0.22: noise | −0.54 | +1.5 / +5.3: consistent |

- **DX-4:** the T0 s2 held-out re-run gives 28.6 vs 28.7, with the same outcome on 99.1% of 588 episodes, so the code is stable. The November T0 held-out results stay the baseline; the LOG-079 baseline condition is met.
- **Smoke tests (LOG-080):** both passed. TTT steps lowered their loss in 97% of steps; detection-then-resample triggered on 5.1% of calls. `x80_dr` started 18:44.
- The m_invar and d1_gate held-out runs are seed 0 only (LOG-078). They were seen before any selection, so they never count for confirmation (LOG-079).

## 2. Disclosure: the masked evaluation of d1_gate already existed

LOG-035 had queued a masked dev evaluation of d1_gate_t3tt_s0 (`AUGUR_TT_OFF=1`) and an offline O1 test. Both ran on 2026-12-05 (`runs/eval/pilot2/ttoff_d1_gate_t3tt_s0`, `runs/o1/d1_gate_t3tt_s0`). On 2026-12-12 the author and Claude had forgotten them and planned to run the masked evaluation again. They were found and read at 19:09.

- **Offline:** action MSE is own 0.3934, true 0.3933, shuffled 0.3933, off 0.3931, so the dependency (off/own) is **0.999**. For T3-TT s0 it is 1.162, so (G-a) holds.
- **Closed loop (dev, paired, n = 420):** masked − on = −2.4. The LOG-035 rule reads this as "no clear difference".
- **Reading:** d1_gate's actions do not use its imagination. Its gain over T0 and T3-TT does **not** come from reading the imagination at test time.

## 3. Consequences

1. **Naming (repair line):** d1_gate is described as "the repair works by learning to switch the harmful imagination off". Its gain over T0 is attributed to training. Whether the foresight target is needed for it is open (Section 4.1). The paper never says the imagination helps at test time for this model.
2. **No `dgen` line.** `dgen` was proposed earlier on 12/12 but not committed. It is not opened, for two reasons:
   - Its version 1 (d1_gate deployed with the imagination masked) is behaviourally the same policy as d1_gate.
   - Its seed-0 dev result already existed (about +1.2 vs T0).

   Counting it as a line would count one result twice. Its generalization meaning is reported in the text of the repair results.
3. **One result, one line.** A run counts as a success for at most one line.
4. **Generalization line:**
   - On held-out, the original route (foresight as a training target) has no robust evidence: T3-TR −0.2, T2-TR −2.9, T5-TR −0.3, and m_invar +1.5 with a dev gain concentrated in one half (DX-3).
   - m_invar is not amplified.
   - The next generalization-line run is the diagnostic in Section 4.1. The LOG-080 backup (TTT) and the queued m_invarrc s1 run as planned.
5. **No axis-targeted versions:** no method's per-axis gains replicate between the lists (DX-2), so per-axis sizes are treated as noise at these sample sizes.
6. **Priority:** once the generalization and repair lines both have candidates, freed GPU time goes to the reasoning line first. Scheduled confirmations are excepted.

## 4. Next runs (registered before any of their results)

### 4.1 Generalization-line diagnostic `gcon_nofs_t3tt_s0` (not a version)

- **Recipe:** the d1_gate recipe (T3 target, TT, `AUGUR_GATE=1`, `AUGUR_COND_DROPOUT=0.5`, init `runs/pretrain/t3_hr_s0`, 30,000 steps, seed 0) with the foresight loss off (`AUGUR_LAMBDA=0`). The conditioning tokens stay but learn no future.
- **Evaluation:** full dev list, paired with d1_gate_t3tt_s0 (same seed); then the offline dependency test.
- **(X81-NOFS):** d1_gate s0 − control.

| Result | Meaning | Prediction |
|---|---|---|
| ≥ +2 | the foresight target contributes; the next generalization version builds on this recipe | 中, 40–50% |
| ≤ 0 | it does not contribute; the original generalization route has no support and the line relies on its backups | 中低, 25–35% |
| between 0 and +2 | unclear | — |

### 4.2 Repair line `rep-v2` = `d1_gate_t5tt_s0`

- **Recipe:** the d1_gate recipe on the T5 target (init `runs/pretrain/t5_hr_s0`, 30,000 steps, seed 0). T5-TT has the largest registered test-time harm (held-out −8.8).

| Tag | Rule | Prediction |
|---|---|---|
| (M-REP2) | offline dependency off/own of rep-v2 < T5-TT s0's (the policy stops depending on its imagination) | holds: 中高, 60–70% |
| (X81-REP2) | dev Plus gain vs T0 ≥ +3 → advances (seed 1 next) | advances: 中低, 25–35% |
| (X81-REP2-R) | dev gain vs the T5-TT dev mean (seeds 0, 1) ≥ +3 → the repair holds on T5 | holds: 中, 45–55% |

- **Early stop:** the dev evaluation runs in two halves (spatial + object, then goal + 10). If the first-half gain vs T0 is ≤ −1.0, the evaluation stops and rep-v2 does not advance.

### 4.3 Checks during training (deviation from LOG-076)

- **What LOG-076 planned:** a mechanism check at about one third of training.
- **Why it changes:** on one GPU, a GPU check would need training to pause, and both processes do not fit in memory.
- **What runs instead:**
  - At the 10,000-step checkpoint, a CPU check: training stops only if the loss is not finite; the gate value is recorded.
  - The mechanism checks run on the GPU after training: O1 for both runs, and M-REP2 before the evaluation of rep-v2.

## 5. Queue

- **Order:** `x80_dr` (running) → `x80_ttt` → `x80_report` → `x81_nofs` → `x81_rep2` → `x81_report` → the rest. The masked run planned earlier is not run because it exists (Section 2).
- `gpu_hold_1226` is removed. SeeAheadVLA keeps the GPU until it is done (author, 12/11).
- Every la_guard deadline in December 2026 is moved to 2027-01-08 23:59, the LOG-038 last-start time.
- **Estimated times:**
  - `x80_dr` about 23:45.
  - `x80_ttt` about 05:45 on 12/13.
  - `x81_nofs` training about 12/13 06:00–21:00; evaluation until about 12/14 01:00.
  - `x81_rep2` until about 12/14 21:00 (earlier if it stops at the half).

## 6. v1 on arXiv

- **Decision:** v1 is not posted now.
- **Why:**
  - No result is confirmed.
  - The only robust lead (d1_gate and Section 4.1) would be disclosed.
  - The rebuttal comes first (author, 12/11).
- **Revisited:** after the stop (2027-01-15), or when a candidate is confirmed.

## 7. Ledger

The version ledger starts in `log/versions.md` (zh: `log/versions.md`; en: `log/en/versions.md`).

Not changed: all other rules (LOG-038 stop window, LOG-076 loop apart from Section 4.3, LOG-079 confirmation, LOG-080).
