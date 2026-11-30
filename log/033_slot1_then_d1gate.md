# LOG-033：凍結前先 slot 1、再 d1_gate；有條件的 C 線工作移到凍結後（只改順序）

> 中文版。英文版為 `log/en/033_slot1_then_d1gate.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-30（UTC+8）
- 前一份：LOG-032（`prereg-v27`，commit 93fe280）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：`m_invar_t3tr_s0` 與 S4。
  - 還沒有結果：TT_OFF、S5、S4k、invarrc、T0-C、`m_invarrc_t3tt_s0`、E1、分布內檢查、slot 1、d1_gate、drift。
  - 若 `eval_ttoff_t3_tt_s0` 的 done 檔已存在，commit 指令會拒絕執行。

---

## 1. 改變

`slot1` 之後的新順序：
1. `dslot1`（d1_gate seed 0）、`s1_d1_gate_t3tt_s0`、`s1_report_gate`、`dslot2`；
2. `train_m_drift_t3tr_s0`、`eval_m_drift_t3tr_s0`；
3. `slot2early`、`t0c1slot`（LOG-030）；
4. 其餘不變：候選 slot、C4、O2 seed 1、detach 與之後的工作。

不移除任何工作。`slot2early` 與 `t0c1slot` 保留原本的條件和凍結時間檢查；凍結後才輪到它們時，會記錄 `not-run`，必要時可在 2026-12-05 之後再跑。

## 2. 原因

- Stage-1 的主要結果最多只需要一次重複驗證，由 slot 1 提供：它跑 seed 0 表現最好的 C 線補救的 seed 1。目前是 `m_invar`，它 seed 0 比 T3-TR s0 高 +2.4，仍在 seed 標準差約 2.6 的範圍內。
- 第二個方法的重複驗證和 T0-C seed 1（LOG-030），Stage-1 用不到。
- 這樣 `d1_gate` seed 0 會在凍結前結束，約 2026-12-04 12:00。凍結前除了 `m_invarrc_t3tt_s0`，D 線還會多一個閉環的方法結果。
- `m_drift` 很可能在凍結後才結束；若是如此，就以凍結後的結果報告。

## 3. 對 LOG-022 輸入的影響

- C-ok 仍可能在凍結時透過 slot 1 成立。
- 凍結時若 T0-C seed 1 不存在，C-ok 照 LOG-030 允許的方式，使用 T0-C seed 0。

## 4. 不改變

- 所有預測與規則。
