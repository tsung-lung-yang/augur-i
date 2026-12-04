# LOG-055: a progress-coding ruler added to the ruler check-up (exploratory)

> English version. The Chinese version is `log/055_progress_ruler.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-04 (UTC+8)
- Previous: LOG-054 (`prereg-v49`, commit abc0ed4)
- Status statement. At the commit of this log:
  - Seen: everything listed in LOG-054.
  - Not seen, because none exists: the fresh-episode confirmation, any ruler check-up result (including its smoke test), d1_gate, the progress basis.
  - The commit command refuses to run if `runs/pg`, `runs/eval/rlog/report.txt` or `runs/eval/la2/confirm/report.txt` exists.
- Not changed: every earlier prediction, criterion and rule. The registered gate keeps the T2 ruler (LOG-051, LOG-053).

## 1. Why

- S5-a (LOG-032) found that the imagination's top components code task and scene. Their R² on the episode phase is only 0.03–0.04.
- A ruler built on the whole imagination may therefore lack the progress information it needs to tell a good candidate from a bad one.
- This log adds the ruler the diagnosis points to. The checkup already simulates the 4 candidates, so scoring them with one more ruler costs no extra rollouts.

## 2. The progress-coding subspace (`scripts/pg_basis.py`)

1. Take z_hat of T3-TT s0 on the same 1,024 validation rows as S5 (clean images).
2. Normalise each token, as `lookahead.sk_error` does, and flatten the result.
3. Remove each task's mean, so that task identity does not count as progress.
4. Take the top 50 principal components. Score each by its R² on the phase (linear + quadratic, as S5). The 10 with the highest R² form the basis (10 × D, orthonormal).

The chosen components and their R² are written to `summary.json` and reported descriptively.

**The ruler "pg".** It is the same error as the S_k ruler, but inside this subspace: the squared norm of the token-normalised difference between imagination and outcome, projected on the basis.

## 3. Prediction and reading

- **(RC-d)** AUC(pg, T3-TT) > AUC(fs, T3-TT).
- The reading of LOG-054 applies unchanged: AUC ≥ 0.60 and at least 0.05 above the random control rk counts as "promising".
- If no ruler is promising, including pg, the paper states that the policy's own imagination carries little information about which candidate succeeds. Training progress into the imagination is then the next step (a new method, outside this paper's Stage-2 plan).

## 4. Queue

- **Inserted after `rlog_smoke`, before d1_gate (about 10 minutes):**
  - `pg_basis_t3tt_s0`: computes the basis, about 5 minutes of GPU.
  - `rlog_smoke_pg`: a second smoke test that includes pg.
- **The already queued `rlog_t3tt_s0`** gets `AUGUR_LA_PG_BASIS=runs/pg/t3_tt_s0/basis.npy`. It uses pg only if the file exists, so a failed basis job cannot stop the check-up.
- **Code.** `lookahead.py` mode `rlog` gains the optional ruler pg, and `rlog_report.py` gains (RC-d). Every other mode is unchanged.
