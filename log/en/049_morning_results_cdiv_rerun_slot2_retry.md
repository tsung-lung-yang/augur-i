# LOG-049: results of the morning of 2026-12-03; candidate diversity rerun; `ttinv1` does not run; `slot2` retried

> English version. The Chinese version is `log/049_morning_results_cdiv_rerun_slot2_retry.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-03 (UTC+8)
- Previous: LOG-048 (`prereg-v43`, commit 3c3971e)
- Status statement. At the commit of this log:
  - Seen: the dev result of `m_invarrc_t3tt_s0`; S5 (S5-a, S5-b, S5-c); E1 and E1-k; the three smoke tests; `runs/pilot2/allocation.json`; the error of `slot2` attempt 1; the error of `cand_div_run`.
  - Not seen, because none exists: any candidate-diversity result, any result of `slot2` (`m_invar_t3tr_s1`), and any lookahead readout of LOG-045 to LOG-048.
  - The commit command refuses to run if `runs/cand_div/*.npz`, `runs/eval/la2/report.txt`, `runs/pilot2/slots/slot2.done`, `runs/eval/pilot2/m_invar_t3tr_s1` or `runs/pilot2/cslots/ttinv1.done` exists.
- Not changed: every registered prediction, threshold and rule. This log records results, fixes one job and states what happens if `slot2` fails again.

## 1. Results against the registered predictions

| Item | Registered prediction | Result | Verdict |
|---|---|---|---|
| `m_invarrc_t3tt_s0` (LOG-032 Section 3-3) | against T3-TT s0 on the same dev episodes: appearance family ≥ +3 and geometric ≥ −2 | appearance family below +3 (exact values in Section 2); overall Plus dev 28.3, −1.4 vs the T0 mean and +1.9 vs T3-TT s0; screening "stop" | does not hold |
| S5-a (LOG-032) | task explains more than phase, in 4 TT models | 4/4 | holds |
| S5-b, `m_invar_t3tr_s0` | its jitter shift ≥ 30% below T3-TR s0's | 41% lower | holds |
| S5-b, `m_invarrc_t3tr_s0` | its RandConv shift ≥ 30% below T3-TR s0's | 81% lower | holds |
| S5-c, `m_invarrc_t3tt_s0` (LOG-034) | its RandConv shift ≥ 30% below T3-TT s0's | 65% lower (0.0560 vs 0.1596) | holds |
| E1 (LOG-008) | more drift or sensitivity → lower held-out score | only action sensitivity vs Plus is below p 0.05 (ρ −0.35, p 0.047); the other five pairs have p 0.10–0.31; T3-R s0 is among the 3 most drifted | partly holds |
| E1-k (k1, LOG-039) | action sensitivity predicts held-out appearance better than feature sensitivity | ρ −0.27 vs −0.10; difference −0.17, 90% bootstrap [−0.66, +0.35] | holds in direction; the interval includes 0 |
| E1-k (k2, exploratory) | — | dev appearance, n 16: ρ −0.51 vs +0.02 | same ordering |
| E1-k (k3) | as registered | feature-sensitivity ratio 0.994, action-sensitivity ratio 1.032 | holds |
| Smoke tests (LOG-043, LOG-047) | the code runs | `la_in_smoke` 3/3; `la_sk_smoke` and `la_t2_smoke` wrote `results.csv`; all three markers "ok" | pass |

How these are reported:
- E1-k is reported as "consistent in direction"; its interval includes zero.
- Feature sensitivity barely varies within a pretraining group (0.0087–0.0093 over all 24 models). So the model-level comparison of E1-k is largely a comparison of groups. This is stated wherever E1-k is reported.
- k1 and k3 hold, so LOG-039 applies: the first C-line method of the search after 2026-12-05 weights the invariance loss by action sensitivity. It is registered as a version before it trains.

## 2. `ttinv1` does not run (case 乙)

- The registered condition (LOG-034 Section 1-1): `m_invarrc_t3tt_s0` against T3-TT s0 on the same dev episodes has appearance family ≥ +3 and geometric family ≥ −2.
- The check was run at the commit of this log with the registered code (`python scripts/dline_extra.py --ttinv1`). Its output, also written to `runs/pilot2/cslots/ttinv1.done`:
  - `2026-12-03 08:12 not-run: seed 0 appearance -0.8, geometric +6.7 vs T3-TT s0 (needs >= +3 and >= -2; n 420)`
- So `ttinv1slot` stays in `runs/queue/pilot2/deferred.jsonl` and is not brought back (LOG-047 Section 3). If it is ever started, it repeats the same check and writes `not-run`.
- Before the freeze, the D line rests on d1_gate as planned (LOG-047). The "read the representation" D-line method is registered in the next log.

## 3. Candidate diversity: fault and rerun

**Fault.**
- `cand_div_run` set `HF_HUB_OFFLINE=1`.
- The dataset loader asked the Hub for the version of `lerobot/libero` and stopped (`OfflineModeIsEnabled`, rc 1, after seconds).
- `la_guard.py` wrote "failed rc=1" and the queue moved on, as designed. `cand_div_report` then wrote a report with no result.
- `e1_run` used the same setting and the same loader without this fault. Why is not known; the fix below does not depend on it.

**Fix.**
- The rerun runs online, as every training job does (`env -u HF_HUB_OFFLINE`).
- `scripts/cand_div.py` is unchanged: the measure D, its thresholds (0.10, 0.50), the 256 rows and seed, the models and views, and the registered prediction D < 0.50 all stay as in LOG-043.
- The failed marker and report move to `runs/cand_div/failed_1203/`.

**Place.** `cand_div_run2` and `cand_div_report2` are inserted right after `slot2`.
- They still end before `la_fs8`, whose skip rule reads `runs/cand_div/report.txt` (LOG-046).
- The start deadline stays 2026-12-04 23:00.

## 4. `slot2` (`m_invar_t3tr_s1`)

**Allocation.**
- `slot2` was the first slot to run, so it decided the allocation at 2026-12-03 04:32 by the registered rule.
- The items are `m_invarrc_t3tr_s1` (item 1, the deferred `slot1`), then `m_invar_t3tr_s1` (item 2), as LOG-041 stated.
- `slot2` runs item 2, `m_invar_t3tr_s1`.

**Fault.**
- Attempt 1 stopped after 2.08 h, at about step 4,800 of 30,000.
- The error was `CUBLAS_STATUS_INTERNAL_ERROR` in the backward pass, a GPU-library error.
- `m_invar_t3tr_s0` trained with the same settings without it, so it is treated as transient.
- The runner started attempt 2 of 3 from step 0 at 06:36, as designed. Expected end: training about 19:30, then the dev evaluation, so about 22:30 on 2026-12-03.

**Rules, registered before any result of `m_invar_t3tr_s1`.**
- If attempt 2 fails, attempt 3 runs, because the title rule rests on this result.
  - Every later job then moves by the same delay.
  - A job that ends after the freeze (2026-12-05 06:00) is reported as post-freeze. This would apply first to d1_gate and its checks.
- If no dev result of `m_invar_t3tr_s1` exists at the freeze, the condition of the title rule (LOG-045 Section 4) counts as not met. The paper then states that seed 1 did not finish.

## 5. Expected times

| Job | Expected end |
|---|---|
| `slot2` | 2026-12-03 ~22:30 (title rule ~23:00) |
| `cand_div_run2`, `cand_div_report2` | 2026-12-03 ~23:00 |
| lookahead jobs and `la2_report` | about 0.5 h later than under LOG-047 |
| d1_gate (`dslot1`) and its offline checks | 2026-12-05 ~03:30 and ~04:30 |

These assume attempt 2 of `slot2` finishes.
