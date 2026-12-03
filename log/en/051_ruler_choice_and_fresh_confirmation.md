# LOG-051: how the ruler is chosen, a confirmation on episodes not used to choose it, and a conditional freeze at 07:30

> English version. The Chinese version is `log/051_ruler_choice_and_fresh_confirmation.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-03 (UTC+8)
- Previous: LOG-050 (`prereg-v45`, commit e8148da)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-050, and the post-hoc geometric check below.
  - Not seen, because none exists: any lookahead readout of LOG-043 to LOG-048, any candidate-diversity result, any result of L1–L3 or of `slot2`.
  - The commit command refuses to run if `runs/eval/la2/report.txt`, any `runs/eval/la2/la_*_n1` or `la_*_fs*` result folder (other than the smoke tests), `runs/eval/la2/confirm`, `runs/cand_div/*.npz` or `runs/pilot2/slots/slot2.done` exists.
- Not changed: every earlier prediction, criterion and rule. In particular, the LOG-048 criterion alone decides the abstract's wording on reasoning, and the title rule of LOG-045 Section 4 is unchanged. The freeze moves only as stated in Section 3.

## 1. The choice of the ruler (registered before any readout)

**The configurations.** Each is read as its gain over its own one-candidate run (n1) on the pilot's LIBERO-Plus episodes (every 10th dev row of each suite, offset 0; 44 episodes). They are listed from simplest to most complex:

| Name | Policy and imagination | Scoring |
|---|---|---|
| `fs4_t3tt` | T3-TT s0 | full imagined future, N = 4 (the default) |
| `fs4_t2` | T2-TT s0 (DINOv2) | full, N = 4 |
| `fs4_inv` | `m_invarrc_t3tt_s0` | full, N = 4 |
| `sk4_t3tt` | T3-TT s0 | only inside S_k, N = 4 |
| `fs8_t3tt` | T3-TT s0 | full, N = 8 |

**The rule** (`scripts/la_confirm.py --decide`):
- The configuration with the largest gain is chosen.
- A tie goes to the earlier one in the table.
- If no gain is above 0, `fs4_t3tt` is chosen.
- The vanilla-LIBERO readout (indist-dir) is a control, not a ruler, and is not a candidate.

**Use.** The chosen configuration is also the ruler of the registered oracle gate (LOG-022 Section 2-4): the policy whose candidates and imagination are used, and the distance in which "closest to the imagined future" is measured. The gate's code is registered before it runs (LOG-050 Section 4).

**Guard against choosing and testing on the same episodes.** The gate reports two results:
- on the full dev list, as registered;
- on the full dev list without the 44 pilot episodes.

Both are written in the paper. Its pass rule stays the registered one (≥ +3 over random choice on the full dev list).

## 2. Confirmation on fresh episodes

**Run rule.** The confirmation runs if either holds:
- the LOG-048 criterion in `runs/eval/la2/report.txt` "points up";
- the chosen gain is ≥ +3 points.

Otherwise its GPU jobs end at once with "not-run".

**Episodes.**
- Every 10th dev row of each suite at offset 5 (`eval_plan.py --every 10 --offset 5`), about 40–44 episodes.
- None of them is used by any lookahead readout.
- `--offset` is new in `eval_plan.py`; its default 0 leaves every other job unchanged.

**What runs.**
- `la_cf_n1`: the chosen policy with one candidate (fs:1, same candidate seed).
- `la_cf_sel`: the chosen configuration.
- About 2 h together (about 3 h if `fs8_t3tt` is chosen).

**Report.**
- `la_cf_report` prints the gain on the fresh episodes with a 90% bootstrap interval, and "reproduced" if the gain is above 0.
- The result is **descriptive**. With about 44 episodes, a true gain of +3 points shows as positive only about 40–50% of the time, so "not reproduced" does not refute the pilot result.
- It changes no criterion. Stage 1 states it in one sentence beside the LOG-048 wording: "reproduced / not reproduced on n fresh episodes".

**Place.**
- `la_cf_decide`, `la_cf_n1`, `la_cf_sel` and `la_cf_report` are inserted right after `la2_report`, before `dslot1`.
- The two GPU jobs start only before 2026-12-05 05:00, so that they end before the freeze.

## 3. Conditional freeze at 07:30

**When it moves.** If `la_cf_sel` runs (the run rule holds), the freeze moves from 2026-12-05 06:00 to **07:30**, so that d1_gate and its offline checks still end before it:

| Job | Freeze at 06:00 (confirmation not run) | Freeze at 07:30 (confirmation run) |
|---|---|---|
| confirmation | — | 2026-12-04 ~11:00–13:00 |
| d1_gate (`dslot1`) | 2026-12-05 ~04:15 | ~06:15 |
| its offline checks | ~05:15 | ~07:15 |
| closed-loop check | ~09:00, post-freeze | ~11:00, post-freeze |

**Effect on writing.** Writing then runs 07:30–15:00, and the submission deadline is unchanged (2026-12-05 19:59 Taipei).

**If `slot2` needs a third attempt.** The LOG-049 rule holds: later jobs move, and anything ending after the freeze is reported as post-freeze. The confirmation is still started if it can begin before 05:00.

## 4. Post-hoc record: the geometric family of `m_invarrc_t3tt_s0`

- **The check.** After the `ttinv1` check (LOG-050), its geometric difference of +6.7 against T3-TT s0 was checked post hoc on the 120 common geometric dev episodes.
- **What it showed.**
  - T3-TT s1 scores 27.5, above the T0 mean of 26.4 (T0 seeds range 22.5–32.5).
  - The paired 90% interval is [+0.0, +13.3].
- **Reading.** T3-TT s0's low geometric score (19.2) is seed noise. The +6.7 is not followed up.
- **What it shows about noise.** One seed on one family varies by up to 10 points between seeds, so single-seed family differences are reported only as descriptive.
