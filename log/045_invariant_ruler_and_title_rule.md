# LOG-045：用不變的想像當尺（探索性）；Stage-1 標題規則

> 中文版。英文版為 `log/en/045_invariant_ruler_and_title_rule.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-02（UTC+8）
- 前一份：LOG-044（`prereg-v39`，commit 6676ae0）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：LOG-044 列出的所有結果。
  - 還沒有結果：
    - `m_invarrc_t3tt_s0`（訓練中）；
    - S5-c、E1、E1-k；
    - LOG-043 的所有工作；
    - `slot2`。
  - 若 `runs/eval/pilot2/m_invarrc_t3tt_s0/plus/results.csv` 或 `runs/eval/la2` 已存在，commit 指令會拒絕執行。
- 不變：所有已登記的預測、規則和條件。

## 1. 為什麼

- 診斷指出：在偏移下，想像的未來會沿著記錄場景的方向偏移（S5），所以它是一把不準的尺，挑不出好的候選。
- 不變性方法讓想像比較不受外觀影響；`m_invar` 讓這種偏移少了 41%（LOG-037）。
- `m_invarrc_t3tt_s0` 是 TT 策略，測試時會依賴自己的想像。它今晚訓練完，LOG-041 的前瞻程式不用改就能在它上面跑。
- 要回答的問題：不受外觀影響的想像，是不是比較準的尺？如果是，C 線、D 線和推理線就匯合成同一個想法。

## 2. 工作（`scripts/make_la2_jobs.py --part inv`）

- **執行：**
  - `la_inv_n1`（fs:1）和 `la_inv_fs4`（fs:4）：用 30k 步的 `m_invarrc_t3tt_s0`，在先導實驗的 44 個 LIBERO-Plus episode 上跑（`--every 10`），候選雜訊相同。
  - 都經過 `la_guard.py`，合計約 1.5 小時。
  - 插在 `la_in_fs4` 之後、`la2_report` 之前。預計約 2026-12-04 04:30 結束。
- **讀數 `inv-dir`**（`scripts/la2_report.py`）：`m_invarrc_t3tt_s0` 的 fs4 − n1 ≥ 0，而且大於 T3-TT s0 的 fs4 − n1（−2.3）。
  - 探索性，只看方向。
  - 不能讓論文把任何方法稱為推理（LOG-022）。
- **沒有 checkpoint 時：**若 `m_invarrc_t3tt_s0` 沒有 checkpoint，兩個工作寫下失敗標記，佇列照常往下走。
- **代價：**之後的 D 線工作晚約 1.5 小時開始。
  - 情況甲：`ttinv1` 約 2026-12-04 21:30 結束；它的開始檢查（LOG-044）仍會通過。
  - 情況乙：d1_gate 約 22:30 結束，閉環檢查約 2026-12-05 03:30。這晚於凍結，所以以凍結後的結果報告。

## 3. 標準：「推理線朝正面」

在任何後續實驗有結果前定下，由 `la2_report.py` 印出。推理線朝正面，需要兩點都成立：
- **讀數：**sk-dir、indist-dir、inv-dir 中至少兩個成立；或者三個增益中至少一個淨贏 ≥ 3 個 episode，而且沒有任何一個淨輸 ≥ 3 個 episode。三個增益是：sk4 − n1、分布內的 fs4 − n1、不變模型上的 fs4 − n1。
- **多樣性：**候選多樣性（LOG-043）不是「沒得挑」。

為什麼用這個標準：
- 只有 44–48 個 episode 時，單一方向幾乎是擲硬幣。
- 在零效果下，「任一個方向成立」的機率超過一半；這個標準把它降到約四分之一。
- 它仍然只是先導程度的讀數，不是檢驗。

## 4. Stage-1 標題規則

- 論文名稱：**SeeAheadVLA**。repo 和紀錄中仍保留內部代號 AUGUR。
- ① 指 `m_invar` 達到 ADVANCED：兩個 seed 的平均比 T0 dev 平均 ≥ +3，且每個 seed 都 ≥ +1（LOG-008 第 5 節）。
- 在凍結時套用：

| 凍結時 | Stage-1 標題 |
|---|---|
| ① 成立 | SeeAheadVLA: Toward Foresight That Generalizes and Reasons in World-Modeling VLAs |
| ① 不成立 | SeeAheadVLA: Why Test-Time Imagination Hurts Generalization in World-Modeling VLAs, and Whether It Can Help as Reasoning |

- 第 3 節的標準只決定摘要中推理那句的寫法：
  - 成立時，寫「oracle 層級的初步跡象」；
  - 不成立時，寫「有登記檢驗的假設」。
- 不論用哪個標題，摘要都要做到三件事：
  - 以診斷開頭（為什麼測試時的想像會傷害泛化）；
  - 把加分寫成初步結果，並註明 seed 數；
  - 寫明推理的主張需要通過登記的閘門，以及 R1、R4，和 R2 或 R3（LOG-022），並寫明搜尋在 2027-01-01 到 2027-01-15 的停止期間內結束（LOG-038）。
- 「Toward」表示目標，不是結果。除非 LOG-022 的條件成立，內文不會把任何方法稱為推理。
