# LOG-080: two evaluation-only backups — detection-then-resample (reasoning line) and test-time self-adaptation (generalization line)

> English version. The Chinese version is `log/080_eval_only_backups.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-12-12 (UTC+8). Previous: LOG-079 (`prereg-v75`). Decided by the author on 2026-12-12, before any run of either method (the commit command checks that `runs/x80` has no results). The held-out seed-0 result of m_invar (31.6) had been seen; that of d1_gate had not.
- **Why now:** both backups need no training, so they run in parallel with the main versions instead of waiting for a main version to fail (author, 2026-12-12). They are queued right after `ho_diag`, so the GPU does not idle while the first batch is designed.
- **Code names:** `x80-dr`, `x80-ttt`. Their version numbers (`rsn-vN`, `gen-vN`) are assigned in `log/versions.md` with LOG-081.

## 1. Detection-then-resample (`scripts/detect_resample.py`, `AUGUR_DR=8`), on d1_gate_t3tt_s0

- **Detection (deployable, no simulator):** at each call c ≥ 2, the registered 1 s imagination error of the prediction made 2 calls earlier is computed against the current frame, exactly as `fs_log.py` does. A sub-env triggers if it has ≥ 4 earlier errors, the error is ≥ μ + max(1.5·sd, 0.1·μ) of those earlier errors, and it has not triggered in the last 4 calls (2 s).
- **Resampling:** candidate 0 is the plain draw (the policy's own noise). If some env triggers, 7 more candidates come from a dedicated generator (seed 20261212). A triggered env executes the candidate whose first 10 actions (real action dims) are farthest from candidate 0. At every call without a trigger, the policy is the plain policy bit for bit (tested).
- **Registered constants** (chosen before any run, not tuned): κ 1.5, rel 0.1, history 4, refractory 4 calls, N 8.

## 2. Test-time self-adaptation (`scripts/ttt.py`, `AUGUR_TTT=1`), on m_invar_t3tr_s0

- **What adapts:** a per-episode affine correction of every camera's image tokens (connector output), e′ = e·(1+γ) + β·rms(e). All weights stay frozen. The parameters are per sub-env, so an episode adapts only on its own frames, whatever else is in its batch (tested).
- **Signal:** at call c ≥ 2, the prediction of call c−2 is recomputed with the current correction. Its training loss (MSE) against the target of the current frame (computed with the correction off) gives one normalised step: γ, β −= η·g/rms(g), then ×0.98, then clipped to ±0.3. The correction is reset at the start of each rollout. With η = 0 the policy is the plain policy bit for bit (tested).
- **Registered constants** (chosen before any run, not tuned): η 0.005, decay 0.98, clip 0.3.

## 3. Runs

- Smoke test first: both methods on 8 episodes of libero_spatial. Each main run needs its smoke line to say `ok`. For TTT, `ok` also requires that a step lowers its own loss in ≥ 80% of steps.
- Then the full dev list (420 episodes), with the same settings as the base model's own dev evaluation (`--phase pilot --batch 8`, seed 1000). Episodes are therefore paired with `runs/eval/pilot2/<base>/plus`.
- Report: `scripts/x80_report.py` → `runs/x80/report.txt`.
- Estimated time: DR about 4.5–5 h, TTT about 5–7 h.

## 4. Registered checks and predictions (independent estimates)

| Tag | Rule | Prediction |
|---|---|---|
| (M-DR-1) | trigger rate 2–30% of calls before the episode ends | holds: 中高 (50–75%) |
| (M-DR-2) | plain-run failure rate of triggered episodes ≥ untriggered + 10 points (the detector finds real trouble) | holds: 中 (40–50%) |
| (M-DR-0) | untriggered episodes agree with the plain run ≥ 90% (code path stable; otherwise gains are not interpretable) | holds: 高 (≥75%) |
| (X-DR) | paired gain vs d1_gate s0 plain ≥ +3 **and** M-DR-0/1/2 hold → advances | advances: 中低 (25–35%) |
| (M-TTT) | from call 6 on, mean imagination error adapted / plain ≤ 0.97 | holds: 中高 (50–65%) |
| (X-TTT) | paired gain vs m_invar s0 plain ≥ +3 **and** M-TTT holds → advances | advances: 低 (15–25%) |

- **Gain for an add-on:** for a method added to an existing checkpoint, "gain" is measured against that checkpoint's own plain evaluation (paired). Measuring against T0 would credit the base model's own effect to the add-on. A candidate needs this gain to average ≥ +3 over two seeds, with each seed ≥ +1. The second seed uses the base's seed-1 checkpoint. Held-out confirmation is against T0 as LOG-079 registers, and the add-on's own held-out gain over its base is reported beside it.
- **Reading the outcome:**
  - Mechanism holds but gain < +3: the signal works but is not what limits success. That is recorded as the diagnosis for the next version.
  - Mechanism does not hold: the design does not do what it was built to do. The next version changes the design, not the constants.
- Not changed: all other rules (LOG-076 loop, LOG-079 confirmation, LOG-038 stop window).
