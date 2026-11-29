# LOG-030：凍結前有條件的 C 線 seed（提早的 slot 2、T0-C seed 1）

> 中文版。英文版為 `log/en/030_cline_conditional_seeds.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-30（UTC+8）
- 前一份：LOG-029（`prereg-v24`，commit b70da54）
- 狀態聲明。本紀錄 commit 時：
  - 補救、S4、T0-C、E1、TT_OFF、分布內檢查都還沒有結果。
  - 若 `eval_m_invar_t3tr_s0` 的 done 檔或 `runs/s4/report.txt` 已存在，commit 指令會拒絕執行。

---

## 1. LOG-028 順序中的兩個缺口

1. slot 1 只會重複一個補救方法。若第二個 C 線方法也通過 seed 0 篩選，它的 seed 1 會落在 slot 2，而 slot 2 在凍結後才跑。
2. T0-C 只有 seed 0。C-ok 要拿補救方法的兩個 seed 平均和它比較，而 seed 的標準差約 2.6 分。

## 2. 緊接在 `slot1` 之後、D 線之前的兩個有條件工作（`scripts/cline_extra.py`）

| 工作 | 只有在下列情況才跑 | 否則 |
|---|---|---|
| `slot2early` | slot 1 已經做出決定；slot 2 分到的是 `m_invar`、`m_invarrc` 或 `m_drift` 的 seed 1 重複實驗；它的 seed 0 在相同 episode 上比 T3-TR s0 高 ≥ +1.5；距離凍結至少還有 16 小時 | 寫下 `not-run` |
| `t0c1slot` | 有 C 線補救方法 ADVANCED（LOG-008 第 5 節：兩個 seed 平均比 T0 dev 平均高 ≥ +3，且每個 seed ≥ +1）；距離凍結至少還有 15 小時 | 寫下 `not-run` |

說明：
- `slot2early` 執行的是 `decide_round1.py --slot 2`，程式本身不變。之後的 `slot2` 工作會看到標記而跳過。
- 加上 +1.5 這個條件，是因為三個 C 線補救都是 T3-TR，而 T3-TR s0 在 dev 上本來就比 T0 平均高 3.5。只通過以 T0 為基準的篩選，可能只代表「沒有弄壞」。
- `t0c1slot` 訓練與評估 T0-C 的方式和 `train_t0c_s0`／`eval_t0c_s0` 完全相同，只是改成 `--seed=1`。
- 若其中任一個工作有跑，後面的 D 線工作（`d1_gate` seed 0、C4 seed 0）可能在凍結後才結束，屆時以凍結後的結果報告。

## 3. 規則修改（LOG-022 第 2-1 節）

凍結時若 T0-C seed 1 存在，**C-ok** 改為拿補救方法的兩個 seed dev Plus 平均和 T0-C 的**兩個 seed 平均**比較；否則照原本，用 T0-C seed 0。

## 4. commit 前的檢查

以假的結果檔，在 dry 模式下執行。`slot2early` 在下列每一種情況都寫下 not-run：
- slot 1 還沒有決定；
- slot 2 分到的不是 C 線項目；
- seed 0 比 T3-TR s0 高不到 +1.5；
- 距離凍結的時間不夠。

條件成立時它會執行。`t0c1slot` 在沒有任何方法 ADVANCED、或時間不夠時寫下 not-run，有方法 ADVANCED 時會執行。

## 5. 不改變

- 所有預測與其餘規則。
- 不移除任何工作。
