# LOG-084: reasoning-line route — best-of-k estimate, a go/no-go rule for "D1, enlarged", and the 5 s ceiling moved earlier

> English version. The Chinese version is `log/084_rsn_route_gate.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-12 (UTC+8). Previous: LOG-083 (`prereg-v79`). The author asked to confirm before choosing the route (20:49) and agreed to register it tonight (20:53). The queue order was decided by Claude on delegation.
- At the time of writing, the 5 s ceiling has not run (`runs/r1/ceil5` has no results; the commit command checks this). The result of rsn-v6 (detection-then-resample) had not been read.

## 1. Best-of-k estimate (read 20:51, from the existing 3 s ceiling; `scripts/r1_bestofk.py`)

- **Data:** 132 items (44 episodes × 3 probe calls). The 4 candidates' eventual outcomes differ in 15.2% of the items.
- **Empirical ceiling (best of j − random):** j = 2 +4.4, j = 3 +6.2, j = 4 +6.8.
- **Beta-binomial fit** (a 0.073, b 0.165): k = 2 +4.1, k = 4 +7.6, k = 8 +10.8, k = 16 +13.7.
- **By probe call (best of 4):** call 4 +7.4, call 12 +6.8, call 24 +6.2.
- **Reading:**
  - The fit overestimates k = 4 by 0.8, and the empirical curve flattens (+0.6 from 3 to 4 candidates). The 8-candidate ceiling is therefore estimated at about +8 to +10.
  - Most of the extra ceiling comes from states where few candidates succeed. Picking those rare candidates is harder, so a scorer's capture may fall as k grows.
  - The sample is small.

## 2. The reasoning line's route (registered before the 5 s ceiling)

The line builds versions on the previous version's components, as ElevateHead did: candidates, future, scorer, timing. Each version fixes the component the diagnosis points to. A version that uses the simulator to roll out candidates is an upper-bound result and is reported as such.

- **Go/no-go for "D1, enlarged"** (8 candidates, the D1 head, the best horizon of the 5 s ceiling, simulator rollouts): the input is the registered (D1L-S6) predicted gate gain at the best horizon. (D1L-S6) is computed with 4 candidates (`r1_d1.py spec_long`, LOG-071).
  - **Go** if 1.3 × (D1L-S6) ≥ +3, that is (D1L-S6) ≥ +2.3. The factor 1.3 is the midpoint of the Section 1 estimate (+8 to +10) over +6.8, and is fixed here before the result. "D1, enlarged" becomes the next reasoning version, rsn-v7. Its code and its own LOG come after the ceiling.
  - **No-go** otherwise. The line then continues with rsn-v6 (if its mechanism holds) and the action-conditioned scorer (now planned as a later version), as decided after rsn-v6's result.
  - The existing LOG-071 rule is unchanged: (D1L-GATE) still decides the 4-candidate D1L run (`r1_d1l_sel`, rsn-v5).
- **Five-version outline** (each step conditional on the diagnosis of the previous one):
  1. "D1, enlarged" (upper bound).
  2. Fix the weakest component; e.g. retrain the scorer on the candidates' own outcomes (offline).
  3. Choose only at moments where candidates differ.
  4. Replace the simulator with action-conditioned imagination (deployable).
  5. Fix version 4's gap.
- **Predictions (independent estimates):**

| Prediction | Estimate |
|---|---|
| Go (D1L-S6 ≥ +2.3) | 中, 40–50% |
| A reasoning version becomes a dev candidate within five versions on this route (upper bound) | 中, 40–50% |
| A deployable reasoning version becomes a dev candidate | 低, 15–25% |

## 3. Queue

- **Move:** `r1_ceil5_smoke`, `r1_ceil5`, `r1_d1l_spec` and `r1_d1l_sel` move to just after `x83_report`, before `x81_rep2`. rep-v2 starts about 12–16 hours later.
- **Why:** the 5 s ceiling decides the reasoning line's route, while rep-v2 extends a line that already has a candidate.
- **Estimated time:** the ceiling and (D1L-S6) about 12/17–12/18, depending on whether gen-v5 runs.

Not changed: everything else (LOG-038, LOG-071, LOG-076 as amended by LOG-081/083, LOG-079–083).
