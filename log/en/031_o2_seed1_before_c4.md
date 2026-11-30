# LOG-031: O2 seed 1 placed before C4 seed 0 (deviation)

> English version. The Chinese version is `log/031_o2_seed1_before_c4.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-30 (UTC+8)
- Previous: LOG-030 (`prereg-v25`, commit fbe6467)
- Status statement. At the commit of this log:
  - No remedy, S4, T0-C, E1, TT_OFF, in-distribution, C4 or O2 seed-1 result exists.
  - The commit command refuses to run if the done file of `eval_m_invar_t3tr_s0` or `runs/s4/report.txt` exists.
- This is a **deviation** from LOG-024, which ran O2 seed 1 only in time C4 left free. C4 runs, because S2-a holds for T3 seed 0 (LOG-027).

---

## 1. Change

- `o2s1slot` and `o2_report_s1` move to right after `cslot2`, before `c4slot1` and `c4slot2`.
- `o2s1slot` runs with `AUGUR_O2S1_FORCE=1`. It then no longer requires C4 to be skipped.
- Its freeze check is kept: it runs only if training plus the test can end before the freeze, counting 9.5 h for both.
- C4 itself is unchanged, with the same condition and the same rule. It now runs after O2 seed 1 and will probably end after the freeze. In that case it is reported as a post-freeze result.

## 2. Reason

- O2 supports one of the three main findings (LOG-026): an expert trained with true futures can use accurate foresight. It has one seed.
- C4 seed 0 is a D-line gate. At best it repairs the TT harm (LOG-021 Section 4, LOG-022 Section 1). It asks nearly the same question as `d1_gate`, which still runs before the freeze.
- Its uncertainty head targets the total imagination error. Most of that error lies in directions the expert hardly responds to (LOG-027), and LOG-029 plans to retarget the head to SWE after 2026-12-05.
- With O2 seed 1 before the freeze, the LOG-024 rule applies at the freeze: O2-ok needs (a) and (b) in both seeds. O2-ok stays false whatever seed 1 shows, because seed 0 failed (a). Seed 1 is also path A's gate (LOG-026).

## 3. Expected times (rough)

| Job | Before | After |
|---|---|---|
| O2 seed 1 | after the freeze | about 2026-12-04 12:00 |
| C4 seed 0 | about 2026-12-04 15:30 | after the freeze |

## 4. Checks before this commit

On a stub interpreter:
- without the flag, the script still skips when the marker of `c4slot1` is missing;
- with the flag, it trains with `--seed=1` and tests regardless of C4;
- with the flag, it still skips when the end time would pass the freeze.

## 5. Not changed

- Every prediction and every other rule.
- No job is removed.
