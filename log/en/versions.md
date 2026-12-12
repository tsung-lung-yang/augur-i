# Version ledger (started LOG-081)

> English version; the Chinese version is `log/versions.md`. If they differ, this English version governs.

- **Scope:** versions named in LOG-071 to LOG-082. Earlier exploratory items keep their code names and are not numbered here. A later LOG corrects any omission.
- **Numbering:** in registration order within each line.
- **Diagnostics:** listed but not numbered; they cannot count as a line's success.

| Line | Version | Code name | What | Status (2026-12-12) |
|---|---|---|---|---|
| gen | gen-v1 | m_invar_t3tr | appearance invariance of the imagination (colour jitter), TR | dev +2.7 (4 seeds); held-out s0 +1.5; DX-3: dev gain concentrated in one half; not amplified (LOG-081) |
| gen | gen-v2 | m_invarrc_t3tr | gen-v1 with a RandConv view | s0 dev 36.7; s1 queued |
| gen | gen-v3 | c_actinv_t3tr | gen-v1 + action-space invariance | C-2 −4.3; did not advance |
| gen | gen-v4 | x80-ttt | test-time self-adaptation on m_invar s0 (LOG-080) | running |
| gen | gen-v5 | gen5_fs03_t3tt | d1_gate recipe, foresight weight 0.3 (LOG-082); seed 0 only if (X81-NOFS) >= +2 | queued (conditional) |
| gen | diagnostic | gcon_nofs_t3tt | d1_gate recipe without the foresight loss (LOG-081) | queued |
| rep | rep-v1 | d1_gate_t3tt | gated imagination + conditioning dropout 0.5, TT | dev +3.6, +3.1 (2 seeds): candidate; held-out s0 +3.9 (seen, does not count); offline dependency 0.999 |
| rep | rep-v2 | d1_gate_t5tt | rep-v1 recipe on the T5 target (LOG-081) | queued |
| rsn | rsn-v1 | b_prog (direction B) | progress-head selection | B gate +1.0; did not advance |
| rsn | rsn-v2 | D4 | replanning on imagination error | gate −2.1; did not advance |
| rsn | rsn-v3 | D1 | outcome-trained selector, 3 s | S6 +2.5 at 3 s; no gate |
| rsn | rsn-v4 | D2 | variant of D1 | S6 +0.0; did not advance |
| rsn | rsn-v5 | D1L | D1 with a 5 s lookahead (LOG-071) | queued (5 s ceiling first) |
| rsn | rsn-v6 | x80-dr | detection-then-resample on d1_gate s0 (LOG-080) | running |

**Old → new names** (for reading earlier LOGs):

| Line | Old code name | New name |
|---|---|---|
| gen | m_invar | gen-v1 |
| gen | m_invarrc | gen-v2 |
| gen | c_actinv | gen-v3 |
| gen | x80-ttt | gen-v4 |
| gen | gen5_fs03_t3tt | gen-v5 |
| rep | d1_gate | rep-v1 |
| rep | d1_gate_t5tt | rep-v2 |
| rsn | direction B | rsn-v1 |
| rsn | D4 | rsn-v2 |
| rsn | D1 | rsn-v3 |
| rsn | D2 | rsn-v4 |
| rsn | D1L | rsn-v5 |
| rsn | x80-dr | rsn-v6 |
