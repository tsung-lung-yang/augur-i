# LOG-063: arXiv v1 waits for a confirmed reasoning-line pass (latest 2027-01-31); rules for repeated attempts

> English version. The Chinese version is `log/063_v1_timing_reasoning_rules.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-06 (UTC+8)
- Previous: LOG-062 (`prereg-v57`)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-062.
  - Not seen, because none exists: the direction-B gate and its diagnostics; any result of a batch-3 item.
  - The commit command refuses to run if `runs/eval/bgate/report.txt` or `runs/eval/bgate/sel` exists.
- Scope: rules only. No method, prediction or threshold changes.

---

## 1. arXiv v1 timing (replaces LOG-050 and LOG-059 Section 3-4)

- **v1 is posted when the reasoning line has a confirmed pass** (Section 2), **or on 2027-01-31 at the latest**, whichever comes first.
- If 2027-01-31 comes without a confirmed pass, v1 is posted with the reasoning line as it stands then (detection, and every attempt with its result).
- Why: the reasoning line is the open question of the paper; posting it as an outcome rather than a plan is clearer and does not disclose untested next steps. The cost, accepted: the measure and locate results stay unpublished longer.
- Whether posting during RSS review is allowed is checked against the RSS rules before posting.

## 2. Repeated attempts on the reasoning line

1. **Every version is registered before it runs**, with its bar (≥ +3 points over the plain policy on the full dev list, as the gates of LOG-022/053/059).
2. **A pass counts only after it is confirmed**: the same method must also reach ≥ +3 on a second model seed on the dev list, registered before that run. A single pass is reported as a pass awaiting confirmation.
3. **Every version is reported** in the paper with its result, including the number of versions tried.
4. **Next version only with a diagnosis**: after a failed version, the next one must follow from a registered diagnostic (as LOG-062 Section 4) or a registered new direction (criteria (a)–(e), LOG-059 Section 3-2). After two consecutive failures without a new diagnosis, no further version starts until one is found.
5. **Last start of a new reasoning-line method: 2027-01-25** (replaces 2027-01-08 for this line only). The C and D lines keep 2027-01-08.
6. **GPU priority**: confirmations of the C and D lines (seeds 2–4, held-out preparation) keep priority over new reasoning-line versions when both are ready.

## 3. Not changed

- Every earlier prediction, criterion and rule, including the direction-B gate rule and its diagnostics (LOG-062); the per-line stopping rules of LOG-059 Section 3-1 for the C and D lines.
