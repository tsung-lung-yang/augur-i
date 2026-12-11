# LOG-078: held-out evaluation of m_invar and d1_gate with seed 0 only; seed 1 deferred; (HO-m), (HO-d) not judged now

> English version. The Chinese version is `log/078_heldout_one_seed.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-11 (UTC+8). Previous: LOG-077 (`prereg-v73`). Decided by the author on 2026-12-11, before any held-out result of either method exists (the commit command checks).
- **Change (amends LOG-073 Section 3 and LOG-077):** only seed 0 of m_invar and of d1_gate is evaluated on the held-out split now. Seed 1 is not run now; `ho_peek` is dropped. Reason: to start the version loop (LOG-076) about half a day earlier and keep the GPU for it.
- **Consequence:** (HO-m) and (HO-d) need two seeds and are **not judged** now. The seed-0 results are reported as descriptive, one seed, and used only as diagnosis (DX-1 to DX-4 run on the seeds that exist). They support no claim: as LOG-073 showed, one seed can mislead.
- **Later:** if m_invar or d1_gate (or a version built on it) is selected at the stop, it is confirmed with three seeds on the fresh confirmation list (LOG-076 Section 4). Held-out evaluation with more seeds stays with the Charter.
- Not changed: everything else.
