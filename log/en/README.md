# English versions of the logs

Every log exists in two languages:

- `log/NNN_*.md`: Traditional Chinese
- `log/en/NNN_*.md`: English

## LOG-001 to LOG-007

These were first written and committed in Chinese only. Those committed Chinese files are
the timestamped pre-registration record and are not modified. The English files for them
were added on 2026-11-26 as faithful translations: they add, remove, or reinterpret nothing.
For LOG-001 to LOG-007, the Chinese original governs if the two versions differ.

| Log | Chinese original | Timestamp evidence |
|---|---|---|
| LOG-001 | `log/001_preregistration.md` | tag `prereg-v1` |
| LOG-002 | `log/002_feasibility_week1.md` | `git log -- log/002_feasibility_week1.md` |
| LOG-003 | `log/003_eval_infra_floor_gate.md` | `git log -- log/003_eval_infra_floor_gate.md` |
| LOG-004 | `log/004_training_recipe.md` | `git log -- log/004_training_recipe.md` |
| LOG-005 | `log/005_foresight_pilot_registration.md` | tag `prereg-v2` |
| LOG-006 | `log/006_floor_gate_pretraining.md` | `git log -- log/006_floor_gate_pretraining.md` |
| LOG-007 | `log/007_pilot_result_stage1_registration.md` | tag `prereg-v3` (commit 628c84d) |

## LOG-008 onward

Both versions are written together and committed in the same commit. The English version
governs if the two differ, because it is the version cited in papers.

## Translation conventions

- 推論時 → "test-time" (TT); 只在訓練時 → "training-time only" (TR).
- 預見 → "foresight"; 開發／保留切分 → "dev / held-out split".
- 地板 → "floor" (success rate too low to measure an effect).
