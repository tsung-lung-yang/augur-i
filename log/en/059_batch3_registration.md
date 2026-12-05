# LOG-059: batch 3 — C line action-space invariance; D line two paths in S_k and its random control; mechanism checks of m_invar; direction B (progress-aware foresight) and its gate; direction 3 from the check-up logs; rules to 2026-12-15

> English version. The Chinese version is `log/059_batch3_registration.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-05 (UTC+8)
- Previous: LOG-058 (`prereg-v53`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-058; the closed-loop masking of d1_gate (masked − on −2.4, no clear difference, ended 06:31, before the freeze); the progress-ruler small test recorded not-run; the Stage-1 extended abstract (submitted 2026-12-05).
  - Not seen, because none exists: any result of the T2 gate (`gate_n1`, `gate_sel`, `gate_report`); the official-checkpoint comparison; any result of this log's items; the direction-3 statistic (Section 2-6), which the commit command computes only after the commit and tag.
  - The commit command refuses to run if `runs/eval/gate/report.txt`, `runs/eval/rlog/dir3_report.txt`, `runs/b3`, `runs/eval/bgate` or `runs/e1_mech` exists.
- Scope: the third batch, registered before any of its results. Every new method trains and evaluates in full (no screening run); each has only a code smoke test of about 15 minutes first (Section 4).

---

## 1. Where the three lines stand at this commit

| Line | Status | Consequence (Section 3-1) |
|---|---|---|
| C (generalization) | Met: m_invar ADVANCED on two seeds (LOG-052) | Routine search stops; confirmations continue (seeds 2–4, mechanism, the registered action-space item) |
| D (repair) | Stops the harm on one seed (d1_gate 33.3 ≥ 32.3); closed loop shows it does not use the imagination | Formal status needs d1_gate seed 1 ≥ 32.3. One gain attempt only: the two-path method (Section 2-2) |
| Reasoning | Not met: no scorer works (LOG-054, LOG-057) | The search from 2026-12-15 centres here: direction B (Section 2-5) starts now; direction 3 (Section 2-6) is computed now |

## 2. Items

All training items start from `runs/pretrain/t3_hr_s0`, train S = 30,000 steps with the LOG-004/005 recipe, and are evaluated on the dev list (420 episodes, batch 8), unless stated. Switches are in `scripts/train_augur.py` (off by default; every earlier condition is unchanged). Each item states what a negative result would teach.

### 2-1. C line: action-space invariance added to m_invar (`c_actinv_t3tr_s0`, seed 0)

- **Definition.** m_invar (T3-TR, `AUGUR_INVAR=1`, colour-jitter view on half the batch) plus `AUGUR_ACTINV=1`: λ · w · MSE between the flow velocity predicted from view 2 and the stop-gradient velocity of the training view, with the same noisy actions, flow time and samples, over the 7 real action dimensions (λ = 0.1, w = 1). One extra full pass on view 2 gives both terms.
- **Why.** LOG-039 registered that, because k1 and k3 held, the first C-line method after the freeze weights the invariance by action sensitivity. The change of the actions between views is, to first order, the Jacobian-weighted feature change ‖J Δf‖² (E1's asens), so penalising it is that weighting, without computing J during training.
- **Bars.** (C-1) ≥ +3 over the T0 dev mean. (C-2) ≥ +2 over `m_invar_t3tr_s0` (35.7).
- **Negative.** Action-space invariance adds nothing beyond feature invariance at this seed; the C line keeps m_invar as its method.

### 2-2. D line: both paths guarded inside S_k (`d_twopath_sk_t3tt_s0`, seed 0)

- **Definition.** T3-TT plus `AUGUR_TWOPATH=1` with S_k of T3-TT s0 (`runs/pathb/t3_tt_s0/basis.npy`, 10 × 3,840, fixed during training). On view 2 of half the batch, one extra full pass gives two terms, added as λ · w · (both):
  - **imagination path:** ‖P_S (ẑ(view 2) − sg ẑ)‖² / k — the imagination may not move inside S_k;
  - **direct path:** MSE(v(view 2 | sg ẑ), sg v) — with the clean imagination held fixed, the actions may not move with the image (the path that doubled in L1).
- **Why.** L1 showed that guarding only the imagination moves the harm to the direct path; S4k and O1-k showed the imagination harm is inside S_k.
- **Bars.** (D-1, stop the harm) ≥ TR − 1 = 32.3. (D-2, gain; the only "beat TR" attempt of batch 3) > TR = 33.3.
- **Negative.** Guarding both paths does not lift a TT model to TR; the D line stays at "stop the harm by not depending" (d1_gate).

### 2-3. Random-direction control (`d_twopath_rand_t3tt_s0`, seed 0)

- **Definition.** As 2-2, but the subspace is a random orthonormal 10 × 3,840 basis (seed 20261205). Same size, same weight; only the directions differ.
- **Bar.** (D-3) the S_k version ≥ the random version + 3.
- **Negative.** The gain (if any) of 2-2 does not need the action-sensitive directions. This item is also the seed-0 control planned for paper A.

### 2-4. Mechanism checks of m_invar

- **Stop-gradient (`m_invar_sg_t3tr_s0`, full training).** m_invar whose invariance term does not update the backbone LoRA (`AUGUR_INVAR_DETACH=1`: its gradient on LoRA is computed and removed, as `AUGUR_FS_DETACH` does for the foresight loss). In TR mode the action pathway never reads the foresight head, so the invariance can reach the actions only through LoRA.
  - (M-1) within ±2 of T3-TR s0 (33.3). (M-2) ≤ m_invar s0 − 2.
  - Negative (M-2 fails): the gain does not come through the backbone, and S5-b's reading is wrong.
- **Offline (`e1_drift.py --out runs/e1_mech`, same rows and views as E1; `mech_report.py`).** For each seed i in {0, 1}, m_invar s_i against T3-TR s_i:
  - (M-3) action sensitivity asens is lower in both seeds;
  - (M-4) a ridge probe (grouped 5-fold cross-validation) separates clean from RandConv prefix features less accurately in both seeds.
  - Descriptive: jitter and noise views, fsens.

### 2-5. Direction B: progress-aware foresight (`b_prog_t3tt_s0`, seed 0) and its gate

- **Definition.** T3-TT plus `AUGUR_PROG=10`: a small progress head h (Linear 3,840 → 256, GELU, Linear → 1, sigmoid) is trained on λ · w · [MSE(h(z*), phase) + MSE(h(ẑ), phase)], phase = frame / (episode length − 1) of the 1 s future frame. The first term teaches h to read progress from a true future; the second makes the imagination carry it. λ · w = 1.0, chosen so that the progress term is of the order of the foresight loss.
- **Scorer (`lookahead.py` mode `prog`).** As the oracle lookahead: each of 4 candidates is executed for 1 s in the simulator and restored; the outcome frame's target is read by h; the candidate with the largest predicted progress is executed (success in the look scores best).
- **Why.** S5-a: the imagination encodes the scene, not progress (R² 0.03–0.04); every scorer that compares outcomes with it failed (AUC 0.39–0.47).
- **Gate (B-gate).** On the full dev list, success(prog:4) − success(fs:1) ≥ +3 points, as an episode mean (the LOG-022/053 gate with this scorer). Reported next to the T2 gate. Descriptive: the 7-axis mean, a paired bootstrap 90% interval, and the plain policy (fs:1) against T3-TT s0.
- **Negative.** Teaching the imagination progress is not enough for selection with N = 4; the search after 2026-12-15 moves to other directions.
- **If the T2 gate or the B gate passes:** R1–R4 (LOG-048) are implemented and committed by 2026-12-09 evening, otherwise after 2026-12-11.

### 2-6. Direction 3: disagreement as an uncertainty signal (`dir3_report.py`, CPU)

- **Signal.** From the existing ruler check-up logs (LOG-054; no GPU): per call, the mean over the 4 candidates of the disagreement between the imagination and each candidate's real 1 s outcome; per episode, the mean over its first 4 counted calls. This is a level, not the rank LOG-054 used.
- **Registered (T3-TT s0, signal fs).** (D3-a) AUC for failure ≥ 0.60. (D3-b) AUC(fs) ≥ AUC(rk) + 0.05, rk being the same signal inside a random 10-dimensional subspace.
- Descriptive: sk and pg on T3-TT s0, fs and rk on T2-TT s0. 44 episodes per model; the AUC's standard error is about 0.09.
- A separate claim about detecting trouble; it does not replace any gate.
- **Order.** The commit command commits and tags this log first, then runs `dir3_report.py` once and prints it.

### 2-7. Direction 4: critical moments (descriptive plan, after 2026-12-14)

- From the lookahead logs of the gates: per episode, the first call at which the 4 candidates' 1 s looks differ in reaching success; its frequency and timing in successful and failed episodes. No prediction.
- Optional analyses without GPU: when in the episode the D-line failures appear (direction 7); one limitation sentence for direction 1.

### 2-8. Conditional items

- **Path B training (`pathb_zpert_t3tt_s0`).** Runs only if `runs/pathb/report.txt` says the path B gate holds (`la_guard.py --run-if`). T3-TT whose conditioning (not ẑ) is shifted, with probability 0.5 per sample, by the calibrated size of `calib.json` along a random unit direction inside S_k (the "training perturbations" of LOG-037 Section 4). Bar: ≥ +3 over T3-TT s0.
- **A2 (LOG-029 Section 4)** stays gated on W1. It needs S_k recomputed every 2,000 steps during training, which cannot be tested before 2026-12-09; if W1 holds, it is implemented in the first search round (2026-12-15), not in this queue.

## 3. Rules

### 3-1. Per-line stopping

- A line that meets its bar stops routine search and runs only confirmations: C now; D after d1_gate seed 1 ≥ 32.3; reasoning after a gate passes and R1–R4 are reported.
- The D line attempts "beat TR" only through 2-2 in batch 3.

### 3-2. When a new direction may open (all five)

(a) It comes from a registered check; (b) it has a mechanism; (c) it would change a line's status or main claim; (d) it is registered before it runs; (e) it starts before 2026-01-08 and does not displace the confirmations.

### 3-3. Seeds

- m_invar seeds 2 and 3 run in this queue (around 2026-12-14 to 12-16); seed 4 in January. The C-line confirmation rule is unchanged (mean ≥ +3 over the T0 mean, each seed ≥ +1).

### 3-4. arXiv v1

- Not before the T2 gate and the B gate have results (and R1–R4, if a gate passes). Otherwise wait, at the latest until 2026-12-22 (LOG-050).
- Whether to post during RSS review (anonymity) is decided on 2026-12-09.

### 3-5. Queue

- The runner keeps going on failure (`--keep_going`): a failing job is retried twice and then skipped with its dependents. Conditional jobs use `la_guard.py` and write not-run when their condition fails.
- The order and expected times are in Section 4. They are estimates; each may move by hours.

## 4. Smoke test and order

- **`b3_smoke`** runs right after the job running at commit time (about 15 minutes): each new switch trains 10 steps at batch 8 (C, D, D-random, stop-gradient, B, path B), its `augur_train.json` is checked, and the prog lookahead runs on 2 episodes with the B smoke checkpoint. It writes `runs/b3/smoke/report.txt` and never blocks the queue.
- **Order changes (order only).** The T2 gate (`gate_n1`, `gate_sel`, `gate_report`) moves from the end of the queue to right after the smoke test, as planned for the reasoning line. `dslot2` (d1_gate seed 1, LOG-033) moves after the B gate; the path B check, W1 and the in-distribution jobs keep their relative order after it.
- **Added.** `m_invarrc_t3tr_s1` (RandConv seed 1; its rule is LOG-053's: two-seed mean ≥ +3 over the T0 mean and each seed ≥ +1) and `c6_horizon_t3tt_s0` (LOG-008 Section 9, LOG-009 Section 3-3, through `decide_round1.py --early`), both before 2026-12-16. The paper-B feasibility scripts are not in this queue; they come with the 2026-12-09 zip.
- **Order from the job running at commit time** (estimates):

| Order | Job | Expected end |
|---|---|---|
| ① | official-checkpoint comparison (running) | 2026-12-05 ~11:30 |
| ⓪ | `b3_smoke` | right after ① |
| ② | T2 gate (`gate_n1`, `gate_sel`, `gate_report`; moved forward) | 12-06 ~02:30 |
| ③ | C line `b3_c_actinv_t3tr_s0` | 12-06 ~20:00 |
| ④ | D line `b3_d_twopath_sk_t3tt_s0` | 12-07 ~13:00 |
| ⑤ | direction B training → B gate (n1, sel, report) | 12-08 ~03:00 / ~18:00 |
| ⑥ | d1_gate seed 1 (`dslot2`, moved) | 12-09 ~11:00 |
| ⑦ | random-direction control | 12-10 ~04:00 |
| ⑧ | stop-gradient; offline mechanism | 12-10 ~21:00 |
| ⑨ | path B direction check, W1; path B training if its gate holds | 12-11 ~10:00 |
| ⑩ | m_invarrc seed 1 (added) | 12-12 ~03:00 |
| ⑪ | indist | ~12-13 |
| ⑫ | m_invar seeds 2, 3; c6_horizon (added); batch-3 report | 12-14 to 12-16 |

## 5. Not changed

- Every earlier prediction, criterion and rule, including the T2 gate (LOG-022, LOG-053), the freeze and every number frozen at it.
- No job is removed.
