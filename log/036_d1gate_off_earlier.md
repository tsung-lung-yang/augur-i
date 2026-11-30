# LOG-036：d1_gate 的閉環有／無想像比較，移到緊接在 d1_gate 之後（只改順序）

> 中文版。英文版為 `log/en/036_d1gate_off_earlier.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-30（UTC+8）
- 前一份：LOG-035（`prereg-v30`）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：TT_OFF。
  - 還沒有結果：S4k、invarrc、T0-C、`m_invarrc_t3tt_s0`、d1_gate。還沒讀過 S5 的報告。
  - 若 `runs/s4k/report.txt` 已存在，commit 指令會拒絕執行。

## 改變

`eval_ttoff_d1_gate_t3tt_s0` 與 `d1gate_off_report` 移到緊接在 `d1gate_off_offline` 之後，排在 `dslot2` 與不變性補救的分布內檢查（LOG-034）之前。

## 原因

- 在比較可能的情況下（`ttinv1slot` 沒有跑），d1_gate 閉環的「有想像 vs 遮掉想像」結果（LOG-035）會在凍結前結束，約 2026-12-04 16:30。它決定核心發現的措辭：傷害是「測試時被帶偏」，還是「訓練時養成依賴」？
- `m_invar` 與 `m_invarrc` 的分布內檢查（約 2 小時）因此很可能在凍結後才結束，屆時以凍結後的結果報告。
- 其他工作都不移動。若 `ttinv1slot` 有跑，整段 d1_gate 本來就在凍結後，和之前相同。

## 不改變

- 所有預測與規則。
- 不移除任何工作。
