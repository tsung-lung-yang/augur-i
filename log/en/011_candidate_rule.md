# LOG-011: Three candidate versions and the rule that may give one of them freed slot 2

> English version. The Chinese version is `log/011_candidate_rule.md`, committed in the same commit. If they differ, this English version governs (`log/en/README.md`).

- Date: 2026-11-28 (UTC+8)
- Previous: LOG-010 (`prereg-v5`, commit 968fe5f)
- Status statement: at the commit of this log, round 1 is at its first job (`eval_t0_s2_dev`, restarted after an out-of-memory stop). **No round-1 candidate, no diagnosis of LOG-009 / LOG-010, and none of the three versions below has been run or seen.** The selection rule is therefore fixed before any of its inputs exist.
- Scope: three candidate versions from the cause map (LOG-008 Section 9), their switches (off by default), a rule that decides on 2026-12-03 whether one of them replaces the item of freed slot 2, and the predictions for each.

---

## 1. The three versions (all seed 0, `t3_hr` pretraining, S = 30,000 steps, dev pilot list)

| Item | Cause (LOG-008 Section 9) | Switch | Definition |
|---|---|---|---|
| `c1_pcgrad_t3tr_s0` | C1, foresight gradients reshape the shared backbone | `AUGUR_PCGRAD=1` | T3-TR. For each LoRA tensor, if its foresight-gradient part g and its action part a have a negative dot product, the component of g along a is removed: g ← g − (g·a / ‖a‖²) a. This is PCGrad (Yu et al., 2020), applied per tensor. The conflicting share of tensors is logged. |
| `c3_langc_t3tr_s0` | C3, language grounding weakens (E7, E9) | `AUGUR_LANG_CONTRAST=1.0`, margin 0.1 | T3-TR. On half of each batch, the foresight is computed a second time with the next sample's instruction (samples with identical instruction tokens are left out). Loss term λ × w × hinge(MSE_real − MSE_other + 0.1), on the target MSE. Both passes keep their gradients. |
| `c4_unc_t3tt_s0` | C4, imagination is wrong out of distribution (E3, E4, E8) | `AUGUR_UNC=1.0`, θ₀ = 0, τ = 0.05 | T3-TT. A linear head on the mean query output predicts the foresight error ê ≥ 0 (softplus). It is trained toward the measured error with weight λ × w. The conditioning tokens are multiplied per sample by sigmoid((θ − ê)/τ); ê is detached here and θ is learnable. With θ₀ = 0 the imagination starts almost off, as for the zero gate. |

The CPU test `scripts/test_candidates.py` covers all three:
- **PCGrad:** the result matches the projection computed by hand, and the detach remedy (which shares the hook) is unchanged.
- **Language contrast:** the loss identity holds, the gradients flow, and the term is 0 for identical instructions.
- **Uncertainty gate:** ê ≥ 0 and w ∈ (0, 1); θ and the error head get gradients; with w = 1 the model is identical to the unweighted model; save and reload work.

A version may be trained only after this test prints ALL OK on the training machine.

## 2. Selection rule (applied once, after the LOG-010 reports exist, before slot 2 starts)

All inputs are T3 results, because all three versions are T3. The rules are checked in order, and the first that holds selects:

1. **C4** if, in `runs/eval/cond/report.txt` for T3-TT, **both E3 (b) and E4 hold**.
2. Otherwise **C3** if either of these holds for T3-TR:
   - in `runs/eval/lang/report.txt`, its drop over both suites is at least 10 points smaller than T0's;
   - in `runs/o1/report.txt`, O1 (b) holds for T3.
3. Otherwise **C1** if either `m_detach_t3tt_s0` or `m_drift_t3tr_s0` scores ≥ +2 over its start run (T3-TT s0, T3-TR s0) on the dev Plus mean (`pilot2_report.py`, "vs start").
4. Otherwise **none**: slot 2 keeps its allocation.

Mechanics:
- The selected item replaces slot 2's item with `python scripts/decide_round1.py --override 2 <item> --log LOG-011`.
- The tool refuses if slot 2 holds a seed-1 replication, which keeps priority. In that case slot 3 is used instead, and its result comes after the freeze.
- The tool also refuses if slot 2 has started.
- A report missing at decision time counts as not holding.
- The decision and the values it used are recorded in the Stage-1 freeze record.

## 3. Predictions (each read against its start run of the same seed, dev, and against the T0 mean)

- **C1:**
  - the dev Plus mean is ≥ T3-TR s0 + 2;
  - the language axis and LIBERO-goal improve over T3-TR s0;
  - the logged conflicting share is ≥ 0.3 on average over training. If it is near 0, PCGrad changes little and C1 is not tested.
- **C3:** LIBERO-goal and LIBERO-spatial together improve by ≥ 3 points over T3-TR s0, and the language axis is ≥ the T0 mean − 1.
- **C4:**
  - the initial-state axis is ≥ T3-TR s0 − 1 (TT no longer below TR there);
  - the overall mean is ≥ T3-TT s0 + 3;
  - the mean learned weight w at the end of training is below 0.5 if imagination is mostly unreliable.

Each is one seed on the dev split: screening only. Advancement follows LOG-008 Section 5 (seed 1 if ≥ +3 over the T0 mean, and so on). If a version runs after the freeze, it is reported later.

## 4. Not changed

The round-1 protocol, the freed-slot rule of LOG-009 (except this one possible replacement), and all registered evaluations are unchanged. The switches are off by default, and no registered training uses them.
