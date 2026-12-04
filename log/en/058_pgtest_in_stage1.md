# LOG-058: the progress-ruler small test enters Stage 1 as a post-freeze, descriptive result if it ends by 13:00

> English version. The Chinese version is `log/058_pgtest_in_stage1.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-057 (`prereg-v52`, commit 2863abd)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-057.
  - Not seen, because none exists: d1_gate, any ruler check-up result, the progress-ruler small test, the closed-loop check.
  - The commit command refuses to run if `runs/eval/rlog/report.txt` or `runs/eval/rlog/pgtest_report.txt` exists.

## 1. Rule

- LOG-056 registered the progress-ruler small test as post-freeze and descriptive. LOG-056 did not place it in Stage 1.
- **New rule.** If `rlog_pgtest_report` ends by 2026-12-05 13:00, Stage 1 reports it, labelled post-freeze and descriptive, in one sentence of this form: "selecting with the progress ruler vs random choice among the same 4 candidates, on 44 fresh episodes: X vs Y, difference D, 90% interval [a, b]."
- If the test was skipped because the check-up marked pg "not promising", Stage 1 says so in one clause.
- If the report ends after 13:00, Stage 1 does not mention its result.
- **Limits on the wording.** With 44 episodes the interval is about ±11 points. Whatever the result, Stage 1 does not claim from it that the policy's imagination can select or verify actions. Only the registered gates decide that (LOG-022, LOG-053, LOG-056).

## 2. Timing (expected, not a rule)

- After `d1gate_off_offline` (~04:45): check-up ~2.4 h, closed-loop check ~4.5 h, then this test ~1.2 h. It is expected to end around 12:50–13:00, so it may miss the 13:00 cut.
- The order stays as in LOG-057: the closed-loop check comes first, because LOG-036 ties it to the wording of the core finding.

## 3. Not changed

- Every earlier prediction, criterion and rule, the queue order and every guard.
