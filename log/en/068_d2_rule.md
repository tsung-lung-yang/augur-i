# LOG-068: when design D2 is indicated

> English version. The Chinese version is `log/068_d2_rule.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-07 (UTC+8)
- Previous: LOG-067 (`prereg-v63`)
- Status statement. At the commit of this log: nothing new has been seen since LOG-066. The commit command refuses to run if the direction-B gate report, the S1 report, the S3 report (`runs/spec/b_report.txt`) or the round-1 report exists.

---

## 1. Rule

- **(R1-D2) D2 indicated** iff G_step ≥ +3, S3 does not hold, and the S6 prediction is < +3 at all three horizons (1, 2, 3 s) for the D1 head (or, if D1 did not run, for the direction-B head). Reported by `r1_report.py`.
- Reason: D1 retrains only the head that reads the candidates' outcome targets. If even a head trained for success cannot rank the candidates, the targets themselves lack the information, and only a change of the representation (D2) can help.

## 2. Not automatic

D2 is designed and started with the user (2026-12-11 or later): it is the costliest design (branch data, a new training objective, about 2.5 to 3 days with its gate); its exact form depends on these results, since in this architecture the imagination does not depend on the candidate action (either the outcome-target representation is trained, or the imagination is given the candidate's action); and the GPU is booked with round 1 until about 2026-12-12 in any case.

## 3. Not changed

Every other prediction, criterion and rule.
