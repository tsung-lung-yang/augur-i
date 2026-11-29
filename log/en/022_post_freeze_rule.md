# LOG-022: Decision rule for the direction after 2026-12-05; dose–response of the TT harm (descriptive)

> English version. The Chinese version is `log/022_post_freeze_rule.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-29 (UTC+8)
- Previous: LOG-021 (`prereg-v16`, commit 36215a8)
- Status statement. At the commit of this log:
  - O1, S1, the conditional analysis and B have been seen.
  - O2 is still training. O2, S2, S3, every remedy, T0-C and E1 have produced no result.
  - The commit command refuses to run if `runs/o2/report.txt` exists.
- Scope:
  - A rule that picks the research direction after 2026-12-05 from results that do not exist yet. It is applied at the freeze, 2026-12-04 18:00, and written into the freeze record.
  - A descriptive reading of the already-seen B table.
- Not changed: no job is added, removed or reordered, and no prediction or selection rule before the freeze changes.

---

## 1. Dose–response of the TT harm (descriptive; derived from the seen B table)

B (LOG-021 Section 4) switches the episodes whose T3-TT err_early is above a quantile to the TR outcome. The "vs TR" column equals the kept share times the mean TT − TR among the kept episodes. Dividing by the kept share therefore gives TT − TR within each band of imagination error, on T3 seed 0 with 420 dev episodes (about 105 per quarter).

| err_early band | TT − TR (points) |
|---|---|
| lowest 25% | −0.8 |
| 25–50% | −3.2 |
| 50–75% | −14.0 |
| highest 25% | −8.8 |
| lowest 50% (= E4) | −2.0 (E4 reported −1.9) |
| all | −6.7 |

The table's numbers are rounded to 0.1, so each band carries about ±0.4 of rounding. With about 105 paired binary outcomes per band, the sampling error is several points. The thresholds are in-sample.

Reading:
- Even in the quarter with the most accurate imagination, TT is no better than TR.
- The harm sits in the upper half of the error distribution.
- It is not monotone within that half: the highest quarter is less harmed than the third.
- This is post hoc and descriptive, and enters no rule.

## 2. Decision rule for after 2026-12-05

### 2-1. Inputs (all read at the freeze)

- **C-ok**: a C-line method (`m_invar`, `m_invarrc` or `m_drift`) is ADVANCED under LOG-008 Section 5 by the freeze, **and** its two-seed dev Plus mean is above T0-C's dev Plus mean.
- **O2-ok**: O2 (a) and (b) both hold (`runs/o2/report.txt`, LOG-016 Section 3-3).
- **S3-ok**: S3-a holds for both T2-TT and T3-TT (`runs/s3/report.txt`, LOG-020 Section 2).

### 2-2. Paths

- **Path A, accurate and usable imagination** (eligible if O2-ok). Train the expert to use accurate foresight and make the imagination more accurate. Examples:
  - mixed true/own conditioning as a method, evaluated in closed loop;
  - a T3 version of O2;
  - a shorter flow horizon;
  - flow combined with a semantic target.
- **Path B, an expert robust to imagination errors** (eligible if S3-ok). In training, perturb the conditioning along the directions S3 found the expert sensitive to, so that wrong imagination moves the actions less. It can run together with A.
- **Path C, foresight as a verifier** (always eligible; it is the main path only if neither A nor B is eligible). The policy samples N action chunks. The policy's own foresight scores them and one is executed. The imagination no longer conditions the expert.

### 2-3. Order

1. If C-ok, the C-line method is the main result. The eligible D-line paths follow as the second part of the work.
2. Otherwise, or after that, every eligible path among A and B starts. If neither is eligible, C starts.
3. **Stop-loss.** A path gets at most two methods and at most 14 days of GPU time. It continues only if a method reaches ≥ +2 over its own baseline on the dev list in two seeds. Otherwise the next eligible path in the order A → B → C starts.

### 2-4. Path C: feasibility gate before building

Before any action-conditioned predictor is built, an oracle test bounds what selection can give.
- From a saved simulator state, each of N = 4 candidate chunks is executed in simulation.
- The candidate whose real 1 s outcome feature is closest to the policy's imagined future is executed.
- The control picks one of the same N candidates at random.

Path C goes on only if the oracle is ≥ +3 over the random-choice control on the dev list (seed 0). The exact implementation is registered when the test is written, before it runs.

### 2-5. Path C: claims fixed now

| | Test |
|---|---|
| R1 | Success rises with N ∈ {1, 2, 4, 8} (test-time scaling). |
| R2 | The gain is larger on LIBERO-10 and LIBERO-goal than on LIBERO-object and LIBERO-spatial. |
| R3 | Multi-step lookahead beats one-step lookahead. |
| R4 | Selection by foresight beats both random choice and choice by the policy's own likelihood. |

The paper calls the method test-time *reasoning* only if R1, R4 and at least one of R2 or R3 hold. Otherwise it is called test-time *verification*.

Related work to address: generate-then-verify for VLAs already exists. RoboMonkey (CoRL 2025) uses a separately trained VLM verifier. Path C differs in that the verifier is the policy's own foresight, with no external verifier and no synthetic verifier data. It is also motivated by this study's diagnosis of why conditioning on imagination fails.

## 3. Use in the freeze record

The freeze record (2026-12-04 18:00) lists C-ok, O2-ok and S3-ok with their sources, and the paths this rule selects. Any later departure from this rule is reported as a deviation.
