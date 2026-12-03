# LOG-049：2026-12-03 上午的結果；候選多樣性重跑；`ttinv1` 不跑；`slot2` 重試

> 中文版。英文版是 `log/en/049_morning_results_cdiv_rerun_slot2_retry.md`，在同一個 commit 提交。兩者不同時，以英文版為準（`log/en/README.md`）。

- 日期：2026-12-03（UTC+8）
- 上一篇：LOG-048（`prereg-v43`，commit 3c3971e）
- 狀態聲明。提交本 log 時：
  - 已看到：`m_invarrc_t3tt_s0` 的 dev 結果；S5（S5-a、S5-b、S5-c）；E1 和 E1-k；三個快速測試；`runs/pilot2/allocation.json`；`slot2` 第一次嘗試的錯誤；`cand_div_run` 的錯誤。
  - 尚未看到（因為都還不存在）：任何候選多樣性結果、`slot2`（`m_invar_t3tr_s1`）的任何結果，以及 LOG-045 到 LOG-048 的任何前瞻讀數。
  - 若 `runs/cand_div/*.npz`、`runs/eval/la2/report.txt`、`runs/pilot2/slots/slot2.done`、`runs/eval/pilot2/m_invar_t3tr_s1` 或 `runs/pilot2/cslots/ttinv1.done` 已存在，提交指令會拒絕執行。
- 不變：所有已登記的預測、門檻和規則。本 log 記錄結果、修正一個工作，並說明 `slot2` 再失敗時怎麼辦。

## 1. 結果對照已登記的預測

| 項目 | 已登記的預測 | 結果 | 判定 |
|---|---|---|---|
| `m_invarrc_t3tt_s0`（LOG-032 第 3-3 節） | 在同一批 dev 回合上對 T3-TT s0：外觀類 ≥ +3 且幾何類 ≥ −2 | 外觀類未達 +3（確切數字見第 2 節）；整體 Plus dev 28.3，比 T0 平均 −1.4，比 T3-TT s0 +1.9；篩選結果「停止」 | 不成立 |
| S5-a（LOG-032） | 4 個 TT 模型中，任務解釋的比階段多 | 4/4 | 成立 |
| S5-b，`m_invar_t3tr_s0` | 抖動偏移比 T3-TR s0 低至少 30% | 低 41% | 成立 |
| S5-b，`m_invarrc_t3tr_s0` | RandConv 偏移比 T3-TR s0 低至少 30% | 低 81% | 成立 |
| S5-c，`m_invarrc_t3tt_s0`（LOG-034） | RandConv 偏移比 T3-TT s0 低至少 30% | 低 65%（0.0560 對 0.1596） | 成立 |
| E1（LOG-008） | 漂移或敏感度越大 → 外部測試分數越低 | 只有動作敏感度對 Plus 低於 p 0.05（ρ −0.35，p 0.047）；其餘五組 p 0.10–0.31；T3-R s0 在漂移最大的 3 個之內 | 部分成立 |
| E1-k（k1，LOG-039） | 動作敏感度比特徵敏感度更能預測外部測試的外觀分數 | ρ −0.27 對 −0.10；差 −0.17，90% bootstrap [−0.66, +0.35] | 方向成立；區間包含 0 |
| E1-k（k2，探索性） | — | dev 外觀，n 16：ρ −0.51 對 +0.02 | 順序相同 |
| E1-k（k3） | 依登記 | 特徵敏感度比 0.994，動作敏感度比 1.032 | 成立 |
| 快速測試（LOG-043、LOG-047） | 程式能跑 | `la_in_smoke` 3/3；`la_sk_smoke` 和 `la_t2_smoke` 都寫出 `results.csv`；三個標記都是 ok | 通過 |

報告方式：
- E1-k 寫成「方向一致」；它的區間包含 0。
- 特徵敏感度在同一種預訓練裡幾乎不變（24 個模型都在 0.0087–0.0093 之間），所以 E1-k 在模型層級的比較大多是在比預訓練組別。凡是報告 E1-k 的地方都要寫明這一點。
- k1 和 k3 成立，所以適用 LOG-039：2026-12-05 之後搜尋的第一個 C 線方法，以動作敏感度加權不變性損失。它在訓練前以版本登記。

## 2. `ttinv1` 不跑（乙案）

- 已登記的條件（LOG-034 第 1-1 節）：在同一批 dev 回合上，`m_invarrc_t3tt_s0` 對 T3-TT s0 的外觀類 ≥ +3，且幾何類 ≥ −2。
- 提交本 log 時，用已登記的程式（`python scripts/dline_extra.py --ttinv1`）執行了這個檢查。輸出如下，也寫在 `runs/pilot2/cslots/ttinv1.done`：
  - `2026-12-03 08:12 not-run: seed 0 appearance -0.8, geometric +6.7 vs T3-TT s0 (needs >= +3 and >= -2; n 420)`
- 因此 `ttinv1slot` 留在 `runs/queue/pilot2/deferred.jsonl`，不再排回（LOG-047 第 3 節）。即使日後被啟動，它也會重做同一個檢查並寫下 `not-run`。
- 凍結前，D 線照計畫靠 d1_gate（LOG-047）。「從表示讀取」的 D 線方法在下一篇 log 登記。

## 3. 候選多樣性：錯誤與重跑

**錯誤。**
- `cand_div_run` 設了 `HF_HUB_OFFLINE=1`。
- 資料集載入程式向 Hub 查詢 `lerobot/libero` 的版本，因此停止（`OfflineModeIsEnabled`，rc 1，幾秒內）。
- `la_guard.py` 寫下「failed rc=1」，佇列照設計繼續往下跑。之後 `cand_div_report` 寫出一份沒有結果的報告。
- `e1_run` 用同樣的設定和同一個載入程式，卻沒有發生這個錯誤。原因不明；下面的修正不依賴這個原因。

**修正。**
- 重跑時改為連網執行，和所有訓練工作一樣（`env -u HF_HUB_OFFLINE`）。
- `scripts/cand_div.py` 不變：D 的定義、門檻（0.10、0.50）、256 列和 seed、模型和擾動，以及登記的預測 D < 0.50，都和 LOG-043 相同。
- 失敗的標記和報告移到 `runs/cand_div/failed_1203/`。

**位置。** `cand_div_run2` 和 `cand_div_report2` 插在 `slot2` 之後。
- 它們仍在 `la_fs8` 之前結束；`la_fs8` 的跳過規則讀 `runs/cand_div/report.txt`（LOG-046）。
- 開始期限仍是 2026-12-04 23:00。

## 4. `slot2`（`m_invar_t3tr_s1`）

**分配。**
- `slot2` 是第一個執行的 slot，所以它在 2026-12-03 04:32 依登記規則決定了分配。
- 項目依序是 `m_invarrc_t3tr_s1`（項目 1，即延後的 `slot1`）和 `m_invar_t3tr_s1`（項目 2），和 LOG-041 所寫的一致。
- `slot2` 執行項目 2，也就是 `m_invar_t3tr_s1`。

**錯誤。**
- 第一次嘗試跑了 2.08 h 後停止，約在 30,000 步中的第 4,800 步。
- 錯誤是反向傳播時的 `CUBLAS_STATUS_INTERNAL_ERROR`，屬於 GPU 函式庫的錯誤。
- `m_invar_t3tr_s0` 用同樣設定訓練時沒有發生，因此視為偶發錯誤。
- runner 照設計在 06:36 從第 0 步開始第 2 次（共 3 次）嘗試。預計訓練約 19:30 結束，接著做 dev 評估，所以約 2026-12-03 22:30 結束。

**規則（在 `m_invar_t3tr_s1` 有任何結果之前登記）。**
- 若第 2 次嘗試失敗，第 3 次照跑，因為標題規則取決於這個結果。
  - 之後的工作全部順延同樣的時間。
  - 在凍結（2026-12-05 06:00）之後才結束的工作，以凍結後結果報告。最先受影響的會是 d1_gate 和它的檢查。
- 若凍結時 `m_invar_t3tr_s1` 沒有 dev 結果，標題規則（LOG-045 第 4 節）的條件視為不成立。論文會寫明 seed 1 沒有跑完。

## 5. 預計時間

| 工作 | 預計結束 |
|---|---|
| `slot2` | 2026-12-03 約 22:30（標題規則約 23:00） |
| `cand_div_run2`、`cand_div_report2` | 2026-12-03 約 23:00 |
| 前瞻工作和 `la2_report` | 比 LOG-047 的估計晚約 0.5 h |
| d1_gate（`dslot1`）和它的離線檢查 | 2026-12-05 約 03:30 和約 04:30 |

以上假設 `slot2` 的第 2 次嘗試順利完成。
