# LOG-077：held-out 的順序（兩個方法的 seed 0 先跑，並提早看一次）；DX-4 的重跑改用 T0 seed 2

> 中文版。英文版是 `log/en/077_heldout_order_t0_seed2.md`，在同一個 commit 中提交。兩者不一致時，以英文版為準（`log/en/README.md`）。

- 日期：2026-12-11（UTC+8）。前一筆：LOG-076（`prereg-v72`）。尚無任何 held-out 工作開始。
- **順序（只改順序）：**`ho_m_invar_t3tr_s0 > ho_d1_gate_t3tt_s0 > ho_peek > ho_m_invar_t3tr_s1 > ho_d1_gate_t3tt_s1 > ho_report > ho_t0rerun > ho_diag`。`ho_peek` 在兩個 seed 0 跑完後印出 `ho_report.py`（`runs/eval/main/ho_peek.txt`），讓診斷約提早半天開始。它不做任何判定：(HO-m)、(HO-d) 只依兩個種子判定（LOG-073）。
- **DX-4（LOG-075）改用 T0 seed 2。**只有 seed 2 的訓練 checkpoint 還在（`runs/train/stage1/t0_s2`）；seed 0、1 不在磁碟上。改為在 held-out 上重跑 T0 seed 2（`runs/eval/main_rerun/t0_s2`），與它 11 月的結果（28.7）比較，規則相同。
- 不變：其他一切。
