# LOG-083: a candidate is confirmed on held-out as soon as it exists; d1_gate is selected now (amends LOG-076 and the author's 12/11 timing)

> English version. The Chinese version is `log/083_confirm_on_candidate.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-12 (UTC+8). Previous: LOG-082 (`prereg-v78`). Decided by the author at 20:13, before any held-out result of d1_gate seeds 1–3. The commit command checks that those results do not exist.
- **Why:** the repair line and the new generalization route both rest on one model (d1_gate). Confirming only after the stop (2027-01-15) would leave no time to diagnose and redesign if confirmation fails.

## 1. Rule (replaces "selection at the stop, then confirmation" of LOG-076 and the 12/11 timing)

A line's candidate (LOG-076 rule: two dev seeds, mean ≥ +3 and each ≥ +1 vs T0) is confirmed on held-out as soon as it exists. (CONF) itself is LOG-079 unchanged: three held-out seeds run after selection, Plus mean − T0 held-out mean ≥ +3 and each ≥ +1. Three safeguards apply:

1. **One confirmation per candidate.** A candidate that fails is not adjusted and confirmed again.
2. **Every confirmation attempt is reported.** The paper lists how many candidates were confirmed and every result, so a reader can judge chance passes.
3. **A version redesigned after a failed confirmation is marked.** If its design used held-out results, its confirmation is reported as "after a held-out-informed redesign". Alternatively it is confirmed on a new list, which needs a new T0 baseline (about 16–18 GPU hours).

The search window does not change: last start 2027-01-08 23:59, stop 2027-01-15 (LOG-038).

## 2. d1_gate (rep-v1) is selected now

- **Selection:** d1_gate is the repair line's candidate (dev +3.6 and +3.1) and is selected at 2026-12-12 20:13.
- **Seeds that count:** seeds 1, 2 and 3. Seed 0 (held-out +3.9) was seen before selection and does not count (LOG-079).
  - Seed 1: its checkpoint exists. Held-out evaluation, plus the offline dependency test.
  - Seeds 2 and 3: trained with the exact d1_gate recipe (30,000 steps, LOG-081 smoke and CPU check), then the offline dependency test and the held-out evaluation. No dev evaluation.
- **(CONF-D1):** confirmed if the mean of seeds 1–3 − T0 held-out mean ≥ +3 and each seed ≥ +1.
- **Registered diagnosis**, read in any case and used to explain a failure: per-seed offline dependency (off/own) and gate value. Seed 0 learned to switch the imagination off (dependency 0.999). A seed whose dependency is clearly above 1 uses its imagination at test time and may again be harmed by it.
- **gen-v5 and rep-v2:** confirmed in the same way as soon as they become candidates. Their jobs are queued by a later LOG.

## 3. Queue

- **Order:** `x80_dr` (running) → `x83_ho_s1` → `x83_o1_s1` → `x80_ttt` → `x80_report` → `x81_nofs` → `x82_gen5_s0` → `x82_gen5_s1` → `x83_d1g_s2` → `x83_d1g_s3` → `x83_report` → `x81_rep2` → …
- **Effect on rep-v2:** it moves about 41 GPU hours later. Confirming the model both lines rest on comes first.
- **Estimated times:**
  - d1_gate s1 held-out about 12/13 05:15.
  - Seeds 2 and 3, about 20 hours each: about 12/15–12/16 if gen-v5 does not run, about 12/16–12/17 if it runs.
  - (CONF-D1) report right after seed 3.
  - `python scripts/x83_report.py` can be run at any time.

## 4. Predictions (independent estimates)

| Tag | Prediction |
|---|---|
| (CONF-D1) confirmed | 中高, 50–60% |
| each of seeds 1–3 ≥ +1 vs T0 | 中高, 60–70% |
| all of seeds 1–3 dependency ≤ 1.02 (imagination switched off, as seed 0) | 中, 45–55% |

## 5. Charter

The Charter will state that confirmations were run during the search, under the safeguards of Section 1, and will list every attempt.

Not changed: LOG-079 (CONF), LOG-038, LOG-080–082.
