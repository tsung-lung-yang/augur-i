# LOG-079: candidates are confirmed on the held-out split instead of a new confirmation list (amends LOG-076 Section 4)

> English version. The Chinese version is `log/079_confirm_on_heldout.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-078 (`prereg-v74`). Decided by the author on 2026-12-11, before any held-out result of m_invar or d1_gate and before any candidate exists (the commit command checks the former).
- **Why:** the held-out split already has the T0 baseline (three seeds, LOG-007), so no new baseline is needed; this saves about 16–18 GPU hours.
- **Change:** no new confirmation list is built. **(CONF)** is judged on the held-out split (588 episodes): three seeds of the selected candidate, Plus mean − T0 held-out mean ≥ +3 and each seed ≥ +1 → "confirmed".
- **Baseline condition:** if DX-4 (LOG-075/077) gives "code stable", the November T0 held-out results are the baseline. If not, the T0 baseline is re-established with the current code before any confirmation (seed 2 re-run exists; seeds 0 and 1 have no checkpoint and would be retrained), and the stop record says so.
- **Seeds that count:** only held-out runs made after the candidate is selected count for (CONF). The seed-0 held-out runs of m_invar and d1_gate (LOG-078) were seen before selection, so a candidate built on either is confirmed with three new seeds.
- **Charter:** the held-out split is no longer untouched at Stage 2. The Charter will state this and add either more seeds on held-out or a new list drawn then.
- Not changed: everything else in LOG-076 (loop, mechanism checks, two-seed candidates, selection at the stop) and all other rules.
