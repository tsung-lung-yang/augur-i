# LOG-036: Closed-loop d1_gate on vs masked moved right after d1_gate (order only)

> English version. The Chinese version is `log/036_d1gate_off_earlier.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-035 (`prereg-v30`)
- Status statement. At the commit of this log:
  - Seen: TT_OFF.
  - No result yet: S4k, invarrc, T0-C, `m_invarrc_t3tt_s0`, d1_gate. The S5 report has not been read.
  - The commit command refuses to run if `runs/s4k/report.txt` exists.

## Change

`eval_ttoff_d1_gate_t3tt_s0` and `d1gate_off_report` move to right after `d1gate_off_offline`, before `dslot2` and the in-distribution check of the invariance remedies (LOG-034).

## Reason

- In the more likely case, where `ttinv1slot` does not run, the closed-loop on-versus-masked result for d1_gate (LOG-035) then ends before the freeze, at about 2026-12-04 16:30. It decides the wording of the core finding: is the harm test-time misleading, or dependency from training?
- The in-distribution check of `m_invar` and `m_invarrc` (about 2 h) then probably ends after the freeze, and is then reported as post-freeze.
- Nothing else moves. If `ttinv1slot` runs, the whole d1_gate block is after the freeze, as before.

## Not changed

- Every prediction and rule.
- No job is removed.
