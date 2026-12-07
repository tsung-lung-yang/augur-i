# LOG-069: design D2 runs automatically in round 1; v1 timing (amends LOG-063)

> English version. The Chinese version is `log/069_d2_automatic_v1_timing.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-08 (UTC+8)
- Previous: LOG-068 (`prereg-v64`)
- Status statement. At the commit of this log: seen since LOG-066 at most the plog smoke test and S1 of the direction-B model (12/7 evening), neither of which enters any rule below. Not seen: the direction-B gate, S2/S3/S5, the ceiling, W1/S4, any round-1 design. The commit command refuses to run if the direction-B gate report, `runs/spec/b_report.txt` or `runs/r1` exists.

---

## 1. D2: a success head on richer features of the policy's own representation

- **Why this form.** D2 is indicated (LOG-068) when even a head trained for success on the outcome targets (D1) cannot rank the candidates. The target pools the policy's 8x8 grid of image-token outputs (EMA LoRA, the t3 target) to 2x2 quadrants. If the information that separates the candidates (for example the gripper-object contact) is lost by that pooling, a head on a finer grid of the same outputs should recover it. This keeps the policy and its imagination unchanged, needs no new training of the policy, and can run unattended.
- **Features.** The same VLM outputs pooled to a 4x4 grid (16 tokens), layer-normed (`fs_targets.Targets.frame_both`; the 2x2 target from the same pass is unchanged).
- **Runs if** (LOG-068's rule, now evaluated by `r1_common.d2_indicated`): the direction-B gate does not pass, G_step ≥ +3, S3 does not hold, and the S6 prediction is < +3 at 1, 2 and 3 s for the D1 head (or, if D1 did not run, the direction-B head).
- **Data.** The D1 collection (LOG-067), which now also logs the 4x4 features; it now also runs when D1 itself does not but D2 is indicated by the direction-B head.
- **Head, labels, split, training.** As D1: y = success × 0.99^(T − t); BCE; Adam lr 1e-3, weight decay 1e-4; 4,000 steps of 512; 80/20 episode split (seed 20261207); Linear(16 d, 256), GELU, Linear(256, 1), from scratch.
- **Specs before the gate.** (D2-S2) AUC on the 20% at the 4th call ≥ 0.60. (D2-S6) LOG-066's S6 with this head, computed offline on the 4x4 features the ceiling now logs (candidate run k = 0), per horizon; the best horizon's predicted gate gain ≥ +3.
- **Gate.** (D2-GATE) iff both hold: the direction-B model with prog:4 at that horizon, scoring outcomes with this head (`AUGUR_RICH_HEAD`); (R1-D2 gate) sel − n1 ≥ +3 against the direction-B gate's n1; a pass is "passed, pending confirmation".
- **Order.** After the D1 collection, head and specs: D2 head → D2 specs → D2 gate, before B + direction 3.
- If D2 does not pass, the next step (changing the representation itself) is designed with the user; it is not automatic.

## 2. Changes for the logging

- The ceiling (candidate run k = 0) logs the 4x4 features of every candidate's outcome at 1, 2, 3 s (`rich`, float16).
- The D1 collection logs them for every call (`AUGUR_FS_SAVE_RICH=1`).
- Smoke tests: the ceiling test checks `rich`; the collection test checks `rich`; a new d2 test runs prog:2 with a random head of the right shape.

## 3. v1 timing (amends LOG-063; decided by the author on 2026-12-07)

- arXiv v1 is submitted on **2026-12-16 in the evening (Taiwan)**, with the results available then. It does not wait for the reasoning line's confirmation, nor for the C and D lines' confirmation seeds; seeds still running are named as in progress.
- If D2 has run, its specs and its first-seed gate are reported; any design that passed one seed is reported as "passed, pending confirmation".
- The LOG-063 content rule stays: results only, no untested next steps; specification documents and registrations are not published.
- v2 follows when a design is confirmed or the confirmation seeds are in.

## 4. Not changed

Every other prediction, criterion and rule.
