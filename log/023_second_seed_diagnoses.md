# LOG-023：S2、S3 加跑第二個 seed；修訂 LOG-022 的規則

> 中文版。英文版為 `log/en/023_second_seed_diagnoses.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-29（UTC+8）
- 前一份：LOG-022（`prereg-v17`，commit cf9225f）
- 狀態聲明。本紀錄 commit 時：
  - O2 仍在訓練。O2、S2、S3、所有補救、T0-C、E1 都還沒有結果。
  - 若 `runs/o2/report.txt` 已存在，commit 指令會拒絕執行。
- 原因：
  - 到目前為止，所有診斷都只用 seed 0 的模型。
  - seed 的標準差約 2.6 分，而且 seed 0 的結果兩個方向都出現過極端值：T3-R s0 比 T0 低 8.2，T3-TR s0 在 dev 上高 3.5。
  - LOG-022 有一部分是根據 S3 來選 12/5 之後的方向。如果那只是 seed 0 的特例，可能讓兩週的工作走錯方向。

---

## 1. 新工作（排在 `s3_report` 之後）

| 工作 | Checkpoint |
|---|---|
| `s2_t2_tt_s1`、`s3_t2_tt_s1` | `runs/train/stage1/t2_tt_s1` |
| `s2_t3_tt_s1`、`s3_t3_tt_s1` | `runs/train/pilot/t3_tt_s1` |
| `s2_t5_tt_s1`、`s3_t5_tt_s1` | `runs/train/pilot/t5_tt_s1` |
| `s2_report_s1`、`s3_report_s1` | 寫出 `runs/s2/report_s1.txt` 與 `runs/s3/report_s1.txt` |

- 方法、資料列、雜訊、外觀變化與方向都和 LOG-019 第 3 節、LOG-020 相同，只有 checkpoint 不同。
- 報告函式現在也會印出 seed 1 模型的 S2-a、S2-b、S3-a、S3-b。計算方式不變。
- 成本：約 2.5 小時，全部是離線分析。之後的每個工作都會延後差不多的時間。

## 2. 修訂 LOG-022

- **S3-ok** 改為：T2-TT 與 T3-TT 的 S3-a **在 seed 0 和 seed 1 都成立**。
- **O2-ok** 仍然只有一個 seed，因為 seed 1 的 O2 要訓練約 8.5 小時，凍結前排不進去；凍結紀錄會註明這一點。若選中路線 A，12/5 之後的第一步是做 seed 1 的 O2（同樣的混合訓練、同樣的測試），只有 O2 (a) 和 (b) 再次成立，路線 A 才繼續。
- **路線 C 的 oracle 測試**（LOG-022 第 2-4 節）在 12/5 之後一開始就做，和選中的路線同時進行。它不改變選路的結果，只是提早取得資訊。
- **S2** 的 seed 1 結果和 seed 0 並列報告。C4 的條件（LOG-019 第 2-2 節、LOG-021）**不改**：仍然只看 `t3_tt_s0`。C4 是篩選用的實驗，它自己的 seed 1 規則已經涵蓋了這一點。

## 3. 不改變

- 不新增、刪除或重排其他工作。
- 凍結前的預測與規則一律不變。
