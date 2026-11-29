# LOG-024：用 C4 空出來的時間跑 seed 1 的 O2

> 中文版。英文版為 `log/en/024_o2_seed1_conditional.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-29（UTC+8）
- 前一份：LOG-023（`prereg-v18`，commit 9f0c05f）
- 狀態聲明。本紀錄 commit 時：
  - seed 0 的 O2 仍在訓練。O2、S2、S3、所有補救、T0-C、E1 都還沒有結果。
  - 若 `runs/o2/report.txt` 已存在，commit 指令會拒絕執行。
- 原因：
  - LOG-023 讓 O2 在凍結前只有一個 seed，因為 seed 1 的 O2 要訓練約 8.5 小時。
  - C4 只有在 T3 的 S2-a 成立時才跑（LOG-019、LOG-021）；不成立的話，佇列會空出約 26 小時。
  - seed 1 的 O2 可以放進這段時間，不會延後任何已登記的工作。

---

## 1. 工作（排在 `c4slot2` 之後）

### `o2s1slot`（`scripts/o2s1_slot.sh`）

只要有下列任一情況，這個工作就什麼都不做，只寫下 `not-run` 標記：
- `c4slot1` 的標記不存在；
- `c4slot1` 跑了 C4；
- 訓練加測試無法在凍結（2026-12-04 18:00）前結束（兩者合計以 9.5 小時計算）。

否則，它會另外訓練並測試一個新模型：
- **訓練**：依 LOG-016 第 3-1 節登記的 O2，seed 1。T5-TT，`AUGUR_MIX_TRUE=0.5`，S = 30,000，輸出到 `runs/train/pilot2/o2_t5mix_s1`。初始化和 seed 0 一樣用 `runs/pretrain/t5_hr_s0`：預訓練只有 seed 0，已登記的 seed 1 模型（例如 `t5_tt_s1`）也都從它出發。
- **測試**：`o1_test.py`，資料列、雜訊和四種條件化都相同，輸出到 `runs/o2/t5mix_s1`。

### `o2_report_s1`

執行 `scripts/o2_report.py --seed 1`，寫出 `runs/o2/report_s1.txt` 與 `runs/o2/summary_s1.json`。seed 0 的報告和檔案都不變。

## 2. 修訂 LOG-022 與 LOG-023

- 凍結時，若 `runs/o2/report_s1.txt` 裡有結果，**O2-ok** 要求 O2 (a) 和 (b) **在兩個 seed 都成立**。
- 若 seed 1 的 O2 沒有跑，O2-ok 仍然只有一個 seed，路線 A 依 LOG-023 從 seed 1 的 O2 開始。

## 3. commit 前的檢查

已用假檔案和替身直譯器檢查過：
- `c4slot1` 標記不存在、C4 有跑、結束時間會超過凍結時，`o2s1_slot.sh` 都會跳過；
- 其餘情況，它會以 `--seed=1` 呼叫訓練和測試，然後寫下標記；
- `o2_report.py` 不加 `--seed` 時，寫出的 seed 0 檔案和以前一樣；
- `o2_report.py --seed 1` 會寫出 `summary_s1.json`。

## 4. 不改變

凍結前的其他工作、預測與規則一律不變。若 C4 有跑，佇列和原本完全一樣。
