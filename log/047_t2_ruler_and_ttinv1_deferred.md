# LOG-047：凍結前加入 T2-TT 想像當第五把尺；`ttinv1slot` 延到凍結後

> 中文版。英文版為 `log/en/047_t2_ruler_and_ttinv1_deferred.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-02（UTC+8）
- 前一份：LOG-046（`prereg-v41`，commit 29dfa5b）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：LOG-046 列出的所有結果，加上 `m_invarrc_t3tt_s0` 的訓練進度（22:13 時 86%，正常）。
  - 還沒有結果：`m_invarrc_t3tt_s0`（尚未評估）、S5-c、E1、E1-k、LOG-043、LOG-045、LOG-046 的所有工作，以及 `slot2`。
  - 若 `runs/cand_div`、`runs/eval/la2`、`runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv` 或 `runs/pilot2/cslots/ttinv1.done` 已存在，commit 指令會拒絕執行。
- 不變：除了 LOG-045 第 3 節的標準（第 2 節）和 `ttinv1slot` 的位置（第 3 節）以外，所有已登記的預測和規則。凍結時間仍是 2026-12-05 06:00（LOG-046）。

## 1. 哪些地圖格子能在凍結前跑

推理線地圖原本提議再加兩格：前瞻距離，以及拿哪一種想像當尺。

- **前瞻距離：不在凍結前跑，而且原本提議的做法不成立。**想像預測的是 1 秒後的畫面（10 個動作；LOG-010），所以前瞻是拿每個候選走 10 步後的結果，和這個預測比較。改成拿 5 步或 20 步後的結果和 1 秒的預測比，等於比較兩個不同時間點。有效的前瞻距離格子，需要一個用其他 foresight 距離訓練的策略（`c6_horizon_t3tt_s0`，還沒訓練）。這格在凍結後登記。
- **想像種類：T2 在凍結前，T5 在凍結後。**
  - **T2-TT** 想像的是未來畫面的 DINOv2 特徵。它的目標由單一畫面算出，和 T3 完全一樣（`fs_targets.Targets.frame_target`），所以前瞻程式不用改就能跑。
  - **T5-TT** 想像的是從目前畫面到未來畫面的光流。它的目標需要兩個畫面，前瞻程式目前還不會算。這格連同那段程式，在凍結後登記。

## 2. 工作與讀數（`scripts/make_la2_jobs.py --part t2smoke` 和 `--part t2`）

**工作。**
- `la_t2_smoke`：T2-TT s0，fs:2，libero_spatial 的前 2 行。插在 `la_sk_smoke` 之後（2026-12-03 早上，約 10 分鐘），讓問題（例如 DINOv2 載入失敗）能及早發現。
- `la_t2_n1`（fs:1）和 `la_t2_fs4`（fs:4）：T2-TT s0（`runs/train/stage1/t2_tt_s0`，30k 步），跑先導實驗的 44 個 LIBERO-Plus episode（`--every 10`），候選雜訊相同。合計約 1.5 小時。
  - 插在 `la_fs8` 之後、`la2_report` 之前。
  - 預計約 2026-12-04 09:30 結束。
- 全部經過 `la_guard.py`。

**讀數 t2-dir。**T2-TT 的 fs4 − n1 ≥ 0，而且大於 T3-TT 的 fs4 − n1（−2.3）。探索性，只看方向。

**標準在任何讀數出來之前再次修改。**推理線朝正面，需要兩點都成立：
- **讀數：**已有的讀數（sk-dir、indist-dir、inv-dir、n8-dir、t2-dir）中，至少一半（無條件進位，且至少兩個）成立。或者其中一個淨贏 ≥ 3 個 episode，而且沒有任何一個淨輸 ≥ 3 個 episode。
- **多樣性：**候選多樣性不是「沒得挑」。

有五個讀數時，門檻是三個。這樣誤判「朝正面」的機率不會隨讀數變多而上升。

**它決定什麼。**這個標準仍然只決定摘要中推理那句的寫法。標題規則（LOG-045 第 4 節）不變。

## 3. `ttinv1slot` 延到凍結後

**移動什麼。**上面多出的 1.5 小時，會在情況甲把 D 線工作推到凍結之後。所以 `ttinv1slot` 從佇列移到 `runs/queue/pilot2/deferred.jsonl`。
- `ttinv1slot` 是 `m_invarrc_t3tt` 的第二個 seed，只有在 seed 0 符合登記的條件時才會跑（LOG-034）。
- Stage-1 論文可以只報告一個 seed，並附上已登記的確認計畫。
- 若條件成立，之後會用另一份紀錄把 `ttinv1slot` 在凍結後加回，屆時再定期限。
- 這個決定在 `m_invarrc_t3tt_s0` 有結果之前做出，與它的結果無關。

**效果。**兩種情況下，d1_gate 現在都會在凍結前跑：

| 工作 | 預計結束 |
|---|---|
| `dslot1`（d1_gate seed 0） | 約 2026-12-05 03:00 |
| 它的離線檢查 | 約 04:00 |
| 它的閉環檢查 | 約 08:00（凍結後，以凍結後的結果報告） |

- 本紀錄之前，只有情況乙會在凍結前跑 d1_gate。現在情況甲也會，取代 `m_invarrc_t3tt` 的第二個 seed。
- 其他工作和開始規則都不變。
