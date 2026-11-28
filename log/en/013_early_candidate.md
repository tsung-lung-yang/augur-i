# LOG-013: Early candidate slots; T0-C and the training remedies before the weight-space candidates

> English version. The Chinese version is `log/013_early_candidate.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-28 (UTC+8)
- Previous: LOG-012 (`prereg-v7`, commit 53398d6)
- Status statement: at the commit of this log, the queue is still at its first job (`eval_t0_s2_dev`). **No input of the LOG-011 rule, no round-1 candidate and no diagnosis exists yet.**
- Reason: under LOG-012, the candidate chosen on 2026-11-29 would wait in slot 1 until round 1 ends (2026-12-02). Run right after it is chosen, its two seeds are known by 2026-11-30, four days earlier. The total GPU time is unchanged; what moves past the freeze is listed in Section 3.

---

## 1. Early candidate slots (`decide_round1.py --cslot 1 | 2`)

Two jobs follow `choose_candidate`:

- **`cslot1`:** trains and evaluates the LOG-011 candidate (rules 1–2) at seed 0, on the dev pilot list, as defined in LOG-011. If no candidate was selected, it writes "no candidate" and ends.
- **`cslot2`:** runs the candidate's seed-1 version, but only if seed 0 scored ≥ +3 over the T0 dev mean (LOG-008 Section 5). Otherwise it writes the seed-0 value and ends, and the GPU moves on at once.

Advancement is unchanged: the two-seed mean must be ≥ +3, and each seed ≥ +1.

A candidate that has run in the early slots is not allocated again in the freed slots. Rule 3 of LOG-011 (C1) is still applied when slot 1 decides, if rules 1–2 selected nothing.

## 2. New order after the diagnoses

The new order is:

1. `choose_candidate`, `cslot1`, `cslot2`;
2. E1;
3. **T0-C** (needed for any tier-2 claim);
4. the four training remedies of round 1;
5. the demonstration videos;
6. **`slot1`**;
7. `w_sim` and the six weight-space candidates;
8. `slot2`, `eval_ttoff_t3_tt_s0`, `slot3`.

The weight-space candidates were rated low-impact (they reduce instability, and are unlikely to exceed T0 by much). They now run after slot 1. If one of them scores ≥ +3 at seed 0, its seed-1 version takes the next freed slot. This is the LOG-012 Section 3 rule, extended to round-1 candidates evaluated after slot 1 decided; slot 1 cannot see them.

## 3. Estimated times and what moves past the freeze

These estimates assume the candidate passes seed 0. If it does not, `cslot2` does not run, and everything after it is about 13 h earlier.

| Job | Estimated finish |
|---|---|
| cslot1 | 11/30 ~07:30 |
| cslot2 | 11/30 ~20:30 |
| E1 | 11/30 ~22:30 |
| T0-C | 12/1 ~11:30 |
| Training remedies | 12/2 00:30 / 13:30, 12/3 02:30 / 15:30 |
| slot1 | 12/4 ~05:00 |
| Weight space | 12/4 ~08:30 to 12/5 ~02:00 (about the first three before the freeze) |
| slot2, masked imagination, slot3 | after the freeze |

Items that end after the freeze (2026-12-04 18:00) are reported in the Stage-1 paper as not yet available and used afterwards (LOG-008 Section 5).

## 4. Checks run before this commit

On synthetic result files:
- with no candidate, both early slots end at once;
- a candidate below +3 at seed 0 runs no seed 1 and is not allocated again;
- a candidate at +6.0 runs its seed 1 in `cslot2`;
- a weight-space candidate at +6.0 evaluated after slot 1 gets its seed-1 version in slot 2.

The reordered queue (50 jobs) passes `run_queue.py --dry_run`.
