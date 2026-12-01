# LOG-041: oracle lookahead pilot before the freeze (exploratory); slot 1 moves after the freeze

> English version. The Chinese version is `log/041_oracle_lookahead_pilot.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-040 (`prereg-v35`, commit b96a91f)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-040.
  - No result yet: T0-C, `m_invarrc_t3tt_s0`, E1, d1_gate, every path B job, every lookahead job.
  - The commit command refuses to run if `runs/eval/pilot2/t0c_s0/plus/results.csv` or `runs/eval/la` exists.
- Not changed:
  - every registered prediction and rule;
  - the path C gate and claims (LOG-022 Sections 2-4 and 2-5);
  - every registered evaluation: the new options are off unless set.

---

## 1. Purpose and status

The Stage-1 title asks whether test-time imagination can help as reasoning. Before the freeze, this pilot looks for the **direction** of an answer.

It is **exploratory** and is **not** the registered R1–R4 tests of LOG-022 Section 2-5:
- those tests need a learned predictor of each candidate's outcome; here the simulator itself is the world model (an oracle);
- the sample is small (about 44 episodes per condition).

No result of this pilot can make the paper call any method reasoning. The registered oracle gate (LOG-022 Section 2-4: full dev list, seed 0) still runs after the freeze.

## 2. Design (`scripts/lookahead.py`)

- **Policy:** T3-TT s0 (`runs/train/pilot/t3_tt_s0`, 30k steps).
- **Episodes:** every 10th row of each suite of the dev list, in the plan's usual order (`eval_plan.py --every 10`), about 11 per suite. Batch = rows per suite.
- **Candidates:** at every new action chunk, N candidate chunks are sampled with independent noise from a dedicated generator (seed 20261206, reset at the start of each rollout). The imagined future z_hat is the same for all N.
- **Selection:**
  - `fs:N`: every sub-env saves its simulator state, executes the first 10 actions of candidate k (1 s, the foresight horizon), renders the outcome and restores its state. The outcome frame's target is computed as in training and in the conditional analysis (`fs_targets.Targets.frame_target`, through the same observation pipeline as the rollout). The score is the registered foresight error (cosine distance, mean over K tokens) between z_hat and that target. A candidate whose lookahead reaches success scores −1. The lowest score is executed.
  - `med:N`: no lookahead; the medoid candidate (smallest mean squared distance to the other candidates over the whole normalised chunk) is executed. It stands in for the policy's own likelihood, which a flow-matching policy does not give.
  - `fs:1`: the single candidate is executed: the plain policy with the generator's noise, equivalent to random choice among candidates.
- **Execution:** the chosen chunk enters the action queue as usual (n_action_steps 5). Lookahead uses the raw LIBERO environment (no LeRobot step, no auto-reset); every sub-env is restored before the real step.
- **Restore:** the simulator state alone is not enough. The restore also covers the solver warm start, the gripper's smoothed command and the controller's numeric attributes, and the time step. Checked here on LIBERO (robosuite 1.4, MuJoCo 3.2.6): restoring the simulator state only left a difference of 0.026 after 10 steps; with the full restore, the real course after three lookaheads is identical to a run without lookahead (maximum state difference 0).
- **Conditions:** first a smoke test `la_smoke` (fs:2, the first 2 of those rows of libero_spatial, about 10 min), then `la_n1` (fs:1), `la_fs4` (fs:4), `la_med4` (med:4), `la_fs2` (fs:2), in this order, then `la_report`.

## 3. Readouts (`scripts/la_report.py`; no prediction registered)

Success is the mean over the common episodes; about 44 episodes are too few for the 7-axis Plus mean. Each readout is reported as "same direction" or "not". A difference has a 90% interval of roughly ±15 points.

| Readout | Direction looked for | Corresponds to (LOG-022 Section 2-5) |
|---|---|---|
| R1-dir | n1 < fs2 < fs4 | R1 |
| R4-dir | fs4 > n1 and fs4 > med4 | R4 |
| R2-dir | (fs4 − n1) on LIBERO-10 + goal > on object + spatial | R2 |
| gate-dir | fs4 − n1 ≥ 3 | the oracle gate (Section 2-4) |

R3 (multi-step lookahead) is not run.

**Use in Stage 1:**
- If R1-dir, R4-dir and R2-dir all point the same way, Stage 1 may say that an exploratory oracle pilot points in that direction, to be tested in Stage 2.
- Otherwise it says the pilot shows no sign.
- The title remains a question in either case.

## 4. Queue

- **`slot1` moves to `runs/queue/pilot2/deferred.jsonl`** (after the freeze).
  - Its item is seed 1 of `m_invarrc_t3tr_s0`, whose three registered predictions did not hold (LOG-039); it has the least value for Stage 1.
  - Its definition is kept; it returns through a log before it runs.
  - The slot rule is unchanged: the first slot to run decides the allocation by the registered rule (now `slot2`, after the freeze); `slot2` runs item 2 (`m_invar_t3tr_s1`).
- **Lookahead jobs:** inserted right after `eval_t0c_s0`, so that a fault shows on 2026-12-02 and can be fixed before the freeze. Each starts only before 2026-12-03 18:00 (`scripts/la_guard.py`). A job that fails or starts too late writes its marker and never blocks the queue.
- Estimated GPU time: about 4–5 h, against about 17 h freed by `slot1`. `m_invarrc_t3tt_s0` and the jobs after it start about 4–5 h later than under LOG-040; the 2026-12-04 results (d1_gate on/off closed loop, or `ttinv1slot`) still start earlier than under LOG-040.

## 5. Code

- `eval_plan.py --every K`: default 1, unchanged behaviour.
- `eval_mixed.py`: `AUGUR_LOOKAHEAD` adds the lookahead methods to each sub-env and installs the selection; it is unset in every registered evaluation.
- New: `lookahead.py`, `la_guard.py`, `make_la_jobs.py`, `la_report.py`.
- Checked here:
  - on stubs: the selection, the medoid, `eval_plan.py --every`, the report, and that the env factories ship to fresh worker processes;
  - on LIBERO itself: save, lookahead and restore of one sub-env (Section 2).
- Not checked here: the LeRobot rollout and the LIBERO-Plus fork; the smoke test exercises them first.
