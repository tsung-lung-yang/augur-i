# LOG-064: the reasoning line moves to specs first; specs S1–S5 and their bars, registered before any of them is computed

> English version. The Chinese version is `log/064_reasoning_specs.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-06 (UTC+8)
- Previous: LOG-063 (`prereg-v58`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-063.
  - Not seen, because none exists: the direction-B model (training next), its gate, its logs and diagnostics; the W1 run; any of the quantities below for any model.
  - The commit command refuses to run if `runs/spec`, `runs/eval/bgate/report.txt`, `runs/eval/bgate/sel` or `runs/eval/w1/report.txt` exists.

---

## 1. Why: the reasoning line lacks a capability

- The C and D lines repair a capability that exists but is harmed; repair → diagnose → repair suits them.
- The reasoning line lacks one: the imagination does not carry task progress (S5-a), so no scorer built on it chooses well (LOG-054, LOG-062). A version costs about 33 h (training 11 h, gate about 22 h).
- So, inside the same loop: **specs → design → offline spec checks → gate → confirmation on a second seed** (LOG-063). A design that fails a spec check does not run a gate; the next design targets the spec that failed.

## 2. Specs and bars (registered now)

| Spec | Meaning | Measure | Bar |
|---|---|---|---|
| S1 progress | the imagination carries task progress | `s1_check.py`: ridge regression from the imagination to the phase of the 1 s future frame, 1,024 validation rows of S2/S5, 5 folds grouped by episode, held-out R² | R² ≥ 0.30 **and** ≥ R²(T3-TT s0, same measure) + 0.10 |
| S2 success | at the same time, episodes that will succeed and fail read differently | `spec_b_report.py`: AUC at the 4th counted call (LOG-062 diagnostic (2)) | AUC ≥ 0.60 |
| S3 candidates | the 4 candidates differ by more than noise | (a) LOG-062 diagnostic (1) ratio; (b) at calls where the candidates' 1 s looks differ in success, the share where the highest raw predicted progress is a successful one | (a) ≥ 0.25; (b) ≥ 0.65 (fewer than 30 calls: reported only) |
| S4 usable online | the signal needs no simulator | `s4_report.py`: AUC for failure of err_early in the W1 run (imagination vs the frame seen 1 s later, executed actions only) | AUC ≥ 0.60 and lower end of the 90% bootstrap interval > 0.50 |
| S5 policy intact | the new objective does not lower plain success | n1 of the new model vs T3-TT s0 dev, same episodes | ≥ T3-TT s0 − 2 |

- Deviations from the draft (stated): S1 adds "≥ reference + 0.10", because the draft's current value (0.03–0.04) was the R² of the top principal components (S5-a), not this measure; T3-TT s0 is measured with the same procedure in the same job. S4's random-subspace control is not in the W1 logs; the interval bound replaces it.
- Earlier readings of err_early on other runs exist (LOG-021); the W1 run's has not been computed.

## 3. Jobs

- `spec_s1`: right after the direction-B training, before its gate (about 10 minutes); S1 for b_prog_t3tt_s0 and the reference T3-TT s0.
- `spec_b`: after the direction-B gate; S2, S3, S5 for direction B v1.
- `spec_s4`: after `w1_report`.
- The direction-B gate itself runs as registered (LOG-059); its verdict is unchanged by the specs. From the first search round (2026-12-15), a design runs a gate only after passing S1–S3 and S5 (D4, which needs only S4, is evaluated directly).

## 4. Not changed

- Every earlier prediction, criterion and rule, including the direction-B gate, its diagnostics (LOG-062) and LOG-063.
