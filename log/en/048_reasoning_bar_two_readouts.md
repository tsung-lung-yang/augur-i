# LOG-048: the reasoning-line criterion returns to "at least two readouts"

> English version. The Chinese version is `log/048_reasoning_bar_two_readouts.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-02 (UTC+8)
- Previous: LOG-047 (`prereg-v42`, commit a24504f)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-047.
  - No readout of the criterion exists: none of `la_sk4_t3tt_s0`, `la_in_n1`, `la_in_fs4`, `la_inv_n1`, `la_inv_fs4`, `la_p4_s*`, `la_fs8`, `la_t2_n1`, `la_t2_fs4`, nor candidate diversity, has run.
  - The commit command refuses to run if any of their result folders, `runs/cand_div` or `runs/eval/la2/report.txt` exists.
- Not changed: everything except the readout bar of the criterion (LOG-045 Section 3, as amended by LOG-046 and LOG-047).

## 1. Change

The reasoning line points up if both hold:
- **Readouts:** at least **two** of the available readouts (sk-dir, indist-dir, inv-dir, n8-dir, t2-dir) hold; or one of their gains reaches +3 episodes net while none is at −3 episodes net or below.
- **Diversity:** candidate diversity is not "little room to choose".

**Why.** The author chose the bar of two, which LOG-046 set for four readouts.

**What it costs, stated before any result.**
- Each readout rests on 44–48 episodes and is close to a coin flip under no effect.
- With five readouts, "at least two" is met by chance far more often than "at least three": roughly 40–50% versus 25–30% under no effect (rough estimates; the readouts share baselines and are correlated).
- The bar of two therefore says less on its own.

## 2. How the result is reported

So that a reader can judge the weaker bar:
- `scripts/la2_report.py` applies the bar of two as the criterion, and prints the stricter LOG-047 bar (at least half, rounded up; three of five) beside it as descriptive.
- Wherever the Stage-1 abstract or text calls the reasoning line "preliminary signs", it states how many of the five readouts point up (for example, "two of five oracle-level readouts"). It also states that every readout rests on 44–48 episodes.
- The title rule (LOG-045 Section 4) and the registered gate and R1–R4 (LOG-022) are unchanged. No method is called reasoning on the strength of this criterion.
