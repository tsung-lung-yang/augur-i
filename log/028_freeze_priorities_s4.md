# LOG-028：凍結前的佇列優先順序；S4，外觀造成的想像偏移在敏感方向上的投影

> 中文版。英文版為 `log/en/028_freeze_priorities_s4.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-30（UTC+8）
- 前一份：LOG-027（`prereg-v22`，commit 8c50415）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：O1、S1、條件分析、B、O2 seed 0，以及 seed 0 與 seed 1 的 S2、S3。
  - 補救、T0-C、E1、TT_OFF、分布內檢查都還沒有結果。`train_m_invar_t3tr_s0` 正在訓練。
  - 若 `eval_m_invar_t3tr_s0` 的 done 檔已存在，commit 指令會拒絕執行。

---

## 1. 為什麼要改順序

我對剩下工作時間的估計（一張 GPU；訓練加 dev 評估）：
- TT：約 13 小時；
- 雙視角的不變性訓練：約 15.5 小時，每步約 1.35 秒；
- T0-C：約 14.5 小時。

照本紀錄之前的順序，T0-C 約在 2026-12-04 21:00 才結束，晚於凍結；分布內檢查和 E1 也一樣。原因是我自己加的工作及其連帶影響：
- C4 會跑（LOG-027）；
- seed 1 的診斷（LOG-023）；
- TT_OFF 提前（LOG-025）；
- 不變性訓練比較慢。

判定 C-ok（LOG-022 第 2-1 節）和 tier 2 都需要 T0-C。因此依照對凍結的價值重排：
1. C 線補救；
2. T0-C 對照組；
3. 便宜的診斷；
4. seed 1 確認（slot 1）；
5. D 線補救：機率最低，而且最多只能修回 TT 的傷害（LOG-021 第 4 節、LOG-022 第 1 節）。

## 2. `eval_m_invar_t3tr_s0` 之後的新順序

1. S4（新，第 4 節）：`s4_t2_tt_s0`、`s4_t3_tt_s0`、`s4_t5_tt_s0`、`s4_t2_tt_s1`、`s4_t3_tt_s1`、`s4_t5_tt_s1`、`s4_report`
2. `eval_ttoff_t3_tt_s0`
3. `train_m_invarrc_t3tr_s0`、`eval_m_invarrc_t3tr_s0`
4. `train_t0c_s0`、`eval_t0c_s0`
5. `train_m_drift_t3tr_s0`、`eval_m_drift_t3tr_s0`
6. `indist_t2_tt_s0`、`indist_t3_tt_s0`、`indist_t5_tt_s0`、`indist_report`
7. `e1_run`、`e1_report`
8. `slot1`
9. `dslot1`、`s1_d1_gate_t3tt_s0`、`s1_report_gate`、`dslot2`
10. `cslot1`、`cslot2`、`c4slot1`、`c4slot2`、`o2s1slot`、`o2_report_s1`
11. `train_m_detach_t3tt_s0`、`eval_m_detach_t3tt_s0`
12. 其餘照原本的順序：影片、`t5slot`、權重空間、`slot2`、`slot3`。

預估結束時間（粗估，誤差可達數小時）：

| 工作 | 預估結束 |
|---|---|
| S4 | 2026-11-30 約 17:45 |
| TT_OFF | 約 21:45 |
| invarrc | 12-01 約 13:00 |
| T0-C | 12-02 約 03:30 |
| drift | 12-02 約 17:30 |
| 分布內檢查、E1 | 12-02 約 22:30 |
| slot 1（一個項目） | 12-03 約 13:30 |
| `d1_gate` seed 0 | 12-04 約 02:30 |
| C4 seed 0 | 12-04 約 15:30 |
| detach，以及 C4 的 seed 1（如果要跑） | 凍結後 |

## 3. 規則修改（在任何補救有結果之前）

- **slot 1 改為在 `m_invar`、`m_invarrc`、`m_drift` 之後做決定。** LOG-009 原本要等第一輪四個訓練補救都完成。
  - `m_detach` 與權重空間的結果，仍可透過 slot 2、3 既有的檢查（LOG-013）取得 seed 1 重複實驗。
  - LOG-011 規則 3（detach 或 drift 比起點高 ≥ +2 就跑 C1）在 slot 1 時只會讀到 drift，因為那時 detach 還沒有結果。
- **D 線補救移到 slot 1 之後。** 這推翻了 LOG-017 把 `d1_gate` 提前的安排。
- 凍結後才結束的結果，都以凍結後的結果報告，不放進凍結紀錄。這適用於 detach，以及 C4 的 seed 1（如果要跑）。

## 4. S4（`scripts/s4_projection.py`）

問題：外觀變化造成的想像偏移，是不是主要透過專家敏感的方向（S3）傷害動作？

方法：
- 資料列、固定雜訊、外觀變化及其 seed 都和 S2 相同（1,024 列）。
- dz = z(外觀變化) − z(clean)。把 dz 分成落在 clean z 前 10 個主成分上的投影（top）和其餘部分（rest）。
- 一律使用 clean 影像，把想像分別換成 z(clean) + dz、z(clean) + top、z(clean) + rest。
- 傷害 = 動作 MSE 比 clean 增加的量。傷害和平方範數都在三種外觀變化上合計（LOG-027 第 2-2 節）。

登記的預測：針對 T2-TT 與 T3-TT 的 seed 0 和 seed 1，各在這 4 個模型中至少 3 個成立才算成立。
- (S4-a) H_top ≥ H_rest：10 維的 top 部分造成的傷害，至少和其餘所有部分一樣多。
- (S4-b) H_top / E_top ≥ 3 × H_rest / E_rest：每單位平方偏移造成的傷害，top 部分至少是其餘部分的三倍。

T5-TT（seed 0 與 1）只做描述性報告。

成本：約 45 分鐘離線分析。

commit 前的檢查：在一個已知敏感座標的替身模型上，當敏感座標在前幾個主成分中時，程式與報告給出 S4-a、S4-b「成立」；不在時給出「不成立」。

## 5. 不改變

- 所有預測與其他規則。
- 不移除任何工作。
