# LOG-067: designs D4 and D1 run automatically in round 1; the ceiling keeps the candidates' targets; m_invar seed 4

> English version. The Chinese version is `log/067_d4_d1_automatic.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-07 (UTC+8)
- Previous: LOG-066 (`prereg-v62`)
- Status statement. At the commit of this log: nothing new has been seen since LOG-066. The commit command refuses to run if the direction-B gate report, the S1 report or `runs/r1` exists.

---

## 1. Why

LOG-066 left D4 and D1 for 2026-12-11, to be started with the user. They are now written as automatic round-1 jobs with smoke tests, so the GPU can work on them during 2026-12-09 to 12-11. Their trigger rules are the ones LOG-066 already registered (D4 if S4 holds; D1 if S1 or S2 does not hold), plus the conditions below.

## 2. D4: detection-triggered replanning (`lookahead.py` mode `d4:1`, run with n_action_steps 1)

- **Model:** T3-TT s0 (the W1 / S4 model). Plain schedule: every env replans every 5 steps. At those grid steps the 1 s imagination error of the plan made 10 steps earlier is computed exactly as `fs_log.py` does (the W1 error). If it is ≥ θ, that env replans every 2 steps for the next 10 steps.
- **θ:** the 75th percentile of the finite per-call errors of the W1 run.
- **Runs if:** the direction-B gate does not pass and S4 holds.
- **Runs:** `never` (θ = ∞: the plain schedule through the same code, the baseline) and `sel` (θ). Only if the gate passes: `ctrl` (θ = −∞: always replan every 2 steps).
- **Bars:** (R1-D4 gate) sel − never ≥ +3. (R1-D4 detection) sel − ctrl ≥ +2, so the gain needs the detection, not only more replanning. (R1-D4 check, descriptive) never vs W1 within ±5; outside that, the D4 code itself changes the policy and the gate is not interpreted.

## 3. D1: a progress head trained for success (`r1_d1.py`)

- **Runs if:** the direction-B gate does not pass, G_step ≥ +3 and S1 or S2 (of the direction-B model) does not hold.
- **Data:** the direction-B model's plain rollouts on dev-split LIBERO-Plus variants of the 12 dev tasks that are **not in the dev list** (up to 5 per cell, seed 20261207, about 420 episodes), with the target of the frame seen at every call logged (`fs_log.py`, `AUGUR_FS_SAVE_TGT=1`). No held-out task is used.
- **Label:** y = success × 0.99^(T − t) for the frame at env step t of an episode that ends at T (success time or step limit); calls after the end are dropped.
- **Head:** same shape as the direction-B head, trained from scratch with BCE on y (Adam, lr 1e-3, weight decay 1e-4, 4,000 steps of 512) on 80% of the episodes (fixed permutation, seed 20261207). The policy is unchanged, so S5 is the direction-B model's and the gate's n1 is the direction-B gate's n1.
- **Specs before the gate:** (D1-S2) AUC on the other 20%, at the 4th call, for episode success ≥ 0.60. (D1-S6) the LOG-066 S6, computed offline with the new head on the candidates' outcome targets that the ceiling now logs, per horizon (1, 2, 3 s): the best horizon's predicted gate gain ≥ +3. **(D1-GATE)** runs iff both hold, at that horizon (prog:4 with H = 10, 20 or 30).
- **Gate:** (R1-D1 gate) sel − n1 ≥ +3; passing means "passed, pending confirmation".

## 4. Other changes

- The ceiling (LOG-066 section 4) also logs each candidate's outcome targets at 1, 2 and 3 s (float16), for D1-S6. Nothing it reports changes.
- Smoke tests add D4 (2 episodes, θ = 0) and the D1 collection logging (2 episodes).
- **m_invar seed 4** (the fourth seed promised in Stage 1) is queued after seed 3.
- **Order** after the choice: B confirmation → D4 (never, sel) → D1 collection, head, specs → B + direction 3 → D1 gate → D3 → D4 control → round-1 report → confirmations. Cheapest first; D4 first when S4 holds (LOG-064's rule).

## 5. Not changed

Every other prediction, criterion and rule, including LOG-066.
