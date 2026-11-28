# LOG-012: Diagnoses first; the LOG-011 candidate enters the freed-slot list; seed 1 for a named version that passes

> English version. The Chinese version is `log/012_order_amendment.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-28 (UTC+8)
- Previous: LOG-011 (`prereg-v6`, commit 07d9f0f)
- Status statement: at the commit of this log, round 1 is still at its first job (`eval_t0_s2_dev`). **None of the inputs of the LOG-011 rule, no round-1 candidate, and no diagnosis of LOG-009 / LOG-010 exists yet.**
- Reason: the diagnoses that decide the most (O1, the instruction test and the conditional analysis) were queued after round 1, with results on 2026-12-02/03. Run first, their results are known on 2026-11-29. A candidate chosen from them can then run its first seed in a freed slot, and also its second seed before the freeze. The total GPU time is unchanged.

---

## 1. Order of the queue (operational; no definition changes)

### 1-1. New order

Right after `eval_t0_s2_dev` and the CPU test `test_candidates` (inserted with LOG-011), the following run in this order:

1. `o1_{t2,t3,t5}_tt_s0`, `o1_report`;
2. `lang_*` (4 jobs), `lang_report`;
3. `cond_{t2,t3,t5}_tt_s0`, `cond_report`;
4. `choose_candidate` (Section 2);
5. `e1_run`, `e1_report`.

After them comes round 1 (weight space, then the four training remedies), then `slot1`, the videos, T0-C, `slot2`, `eval_ttoff_t3_tt_s0` and `slot3`, as before.

The moves are done with `scripts/queue_move.py`, which refuses a finished job and any move that would put a job before one it needs.

### 1-2. Estimated finish times

| Job | Finish |
|---|---|
| O1 | 11/29 ~01:00 |
| Instruction test | 11/29 ~06:00 |
| Conditional analysis and `choose_candidate` | 11/29 ~18:30 |
| E1 | 11/29 ~20:30 |
| Round 1 | 12/2 ~21:30 |
| slot1 | 12/3 ~10:30 |
| T0-C | 12/3 ~24:00 |
| slot2 | 12/4 ~13:00 |
| Masked-imagination evaluation | 12/4 ~16:30 |

### 1-3. What does not change

The analyses use only stage-1 checkpoints, so their results do not depend on round 1. Round 1 is the same set of jobs, run later. The slot-1 decision still uses all round-1 results available when slot 1 starts.

## 2. When the LOG-011 rule is applied, and where its candidate goes

### 2-1. Rules 1 and 2

Rules 1 and 2 of LOG-011 (C4 from E3 (b) and E4; C3 from the instruction test or O1 (b)) are applied by `scripts/choose_candidate.py` as soon as the reports exist. A missing report counts as not holding, as in LOG-011. The job has no dependencies: it runs even if a report job failed.

The reports now also write JSON summaries, and the script reads only those:
- `runs/eval/cond/summary.json`
- `runs/eval/lang/summary.json`
- `runs/o1/summary.json`

The result is written to `runs/pilot2/candidate.json`.

### 2-2. Rule 3

Rule 3 (C1, if detach or the drift penalty is ≥ +2 over its start) needs round-1 results. It is applied by `decide_round1.py` when slot 1 decides, and only if rules 1 and 2 selected nothing.

The order of the rules is unchanged. Rules 1 and 2 do not use any input of rule 3, so applying them earlier cannot change what they select.

### 2-3. Place in the freed-slot list

The selected candidate is placed in the allocation **right after the seed-1 replications** of LOG-009 rule 1, ahead of `d1_gate`, C5 and C6. Seed-1 replications keep the highest priority.

This replaces the LOG-011 mechanism, in which the candidate could only replace slot 2's item. The `--override` option of `decide_round1.py` stays available, and is used only as LOG-011 describes.

Reason for the priority: the candidate is chosen by a pre-registered diagnosis. `d1_gate`, C5 and C6 are general first tries of the same causes.

## 3. Seed 1 for a named version that passes, within the freed slots

Before slot k ≥ 2 runs, `decide_round1.py` checks every named version that ran in an earlier slot at seed 0: `d1_gate`, `c1`, `c3`, `c4`, `c5`, `c6`.

If such a version scored ≥ +3 over the T0 dev mean, its seed-1 version is inserted into slot k, unless:
- slot k holds a seed-1 replication; or
- the seed-1 version is already allocated.

The remaining items move one slot later, keeping their order.

This is LOG-008 Section 5 (seed 1 after seed 0 ≥ +3) applied to versions that did not exist when the allocation was decided. Advancement is unchanged: the two-seed mean must be ≥ +3, and each seed ≥ +1.

## 4. Checks run before this commit

On synthetic result files:
- the candidate is placed after the seed-1 items;
- a candidate scoring +6.0 at seed 0 in slot 1 gives its seed-1 replication to slot 2, and C5 moves to slot 3;
- with no candidate the allocation is as in LOG-009.

The three reports write their summaries, and `choose_candidate.py` reads them. The reordered queue passes `run_queue.py --dry_run`.
