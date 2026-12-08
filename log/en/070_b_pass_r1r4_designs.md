# LOG-070: if direction B passes its gate — seed-1 confirmation, R1–R4, and round-1 designs when B is not confirmed

> English version. The Chinese version is `log/070_b_pass_r1r4_designs.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-08 (UTC+8)
- Previous: LOG-069 (`prereg-v65`)
- Status statement. At the commit of this log: seen since LOG-066 at most the plog smoke test and S1 of the direction-B model, neither of which enters any rule below. Not seen: the direction-B gate, S2/S3/S5, the ceiling, W1/S4, any round-1 design. The commit command refuses to run if the direction-B gate report, `runs/spec/b_report.txt` or `runs/r1` exists.

---

## 1. Gap closed

Under LOG-066, if the direction-B gate passes, round 1 runs only B's seed-1 confirmation; no design runs, and the claims R1–R4 (LOG-022 Section 2-5; due by 2026-12-09 evening if a gate passes, LOG-059) are not queued. So if B passed once but was not confirmed, or was confirmed but could only be called "verification", the GPU would go to the C/D-line seeds with nothing done on the reasoning line until 12/11. The author raised this on 2026-12-08.

## 2. Rule (evaluated by `r1_decide.py`, now run three times)

| Stage (job) | When | Designs enabled — (R1-DESIGNS) |
|---|---|---|
| initial (`r1_decide`) | after S4 and the ceiling | yes iff the B gate does not pass (as LOG-066) |
| b1 (`r1_redecide_b1`) | after B's seed-1 gate | also yes if the B gate passes and the seed-1 gate does not pass or is not complete |
| r (`r1_redecide_r`) | after the R1–R4 runs | as stage b1: if both seeds pass, no — R1–R4 decide only the name |

- Enabled designs then follow their own LOG-066/067/069 conditions unchanged (D4, D1, D2, B + direction 3, D3). D2's condition "the B gate does not pass" becomes "(R1-DESIGNS) run: yes".
- **R1–R4 run** iff the B gate and the seed-1 gate both pass ((R1-RCHECK) run: yes).
- **If both seeds pass, the reasoning line is confirmed** (LOG-063); round-1 designs are not run. R1–R4 decide only whether it is called "test-time reasoning" or "test-time verification". D1–D4 target a selection that cannot pick good candidates, which a confirmed B already does, so they do not address a failed R claim. A failed claim gets a targeted next step designed with the author on 2026-12-12 (for example, foresight combined with the medoid if R4 fails; more diverse candidates if R1 fails). The GPU meanwhile continues with the confirmation seeds. (Decided by the author on 2026-12-08, before applying this log.)

## 3. R1–R4, made operational (LOG-022 left the implementation to be registered before it runs)

All on the direction-B gate model (seed 0), the full dev list, the gate's candidate generator. The gate's own runs give N = 1 (n1) and N = 4 (sel, 1 s lookahead).

| Claim | Runs | Holds iff |
|---|---|---|
| R1 test-time scaling | prog:2, prog:8 | success(N=8) − success(N=1) ≥ +3, and no step 1→2→4→8 drops by more than 2 points |
| R2 harder suites gain more | none (the gate's runs, split by suite) | gain (sel − n1) on LIBERO-10 + LIBERO-goal episodes > gain on LIBERO-object + LIBERO-spatial episodes; "not computable" if a group is absent |
| R3 multi-step beats one-step | prog:4 with AUGUR_LA_H=1 (0.1 s) | sel (1 s lookahead) − that run ≥ +3 |
| R4 beats random and likelihood | med:4 | sel − n1 ≥ +3 **and** sel − medoid ≥ +3 |

- **Random choice is n1.** A uniformly random pick among N i.i.d. candidates has the distribution of one draw, so the random-choice control is the gate's n1; no extra run.
- **Likelihood is the medoid.** A flow-matching policy gives no likelihood; the medoid of the N candidates (mode med, LOG-041) stands in, as before. This is a deviation from LOG-022's wording, stated here before any result.
- **Naming (LOG-022):** "test-time reasoning" iff R1, R4 and (R2 or R3) hold; otherwise "test-time verification".
- Order: medoid, one-step, N = 2, N = 8 (cheapest first). Smoke test `(smoke-r)`: prog:8 with AUGUR_LA_H=1 on 2 episodes; R3's and R1's N = 8 runs need it.

## 4. Fix

`r1_common.line_has` searched the text anywhere in the line, so `"(smoke-x) FAILED"` matched `"ok"` (in "smoke"). A failed smoke test would not have blocked its jobs. It now searches only after the prefix. No result exists yet, so nothing seen depends on it.

## 5. Order in the queue

`r1_decide > r1_b1_train > r1_b1_n1 > r1_b1_sel > r1_redecide_b1 > r1_r_med > r1_r_h1 > r1_r_n2 > r1_r_n8 > r1_redecide_r > r1_d4_never > …` (the rest as LOG-069). If the B gate does not pass, the new jobs are "not-run" in seconds and nothing changes.

## 5b. R1–R4 for a design that passes (asked by the author on 2026-12-08, before any result)

- LOG-022's naming rule applies to every **selection** method, not only to direction B. A round-1 design that picks among candidates (D1, D2, D3, B + direction 3) and passes its gate is called "passed, pending confirmation"; once its second seed also passes, R1–R4 run on it with the thresholds of Section 3, unchanged. Each run uses the design's own settings (its head and horizon); R3's one-step run keeps the design's head with AUGUR_LA_H=1, and for D3 the comparison is its own horizon against one step. Only after that is it called "test-time reasoning" or "test-time verification".
- D4 does not select among candidates (N = 1; it replans when the imagination error is high). R1 and R4 do not apply, so D4 is never called reasoning; if it passes, it is reported as detection-triggered replanning.
- The second seed and these runs are registered with the confirmation (p104, 2026-12-12), before they run. Until then, any text says "passed once" and makes no reasoning claim.

## 6. Not changed

Every other prediction, criterion and rule. The next registration (12/12) is `prereg-v67`.
