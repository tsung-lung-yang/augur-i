# LOG-061：方向 3 在新回合上重現；第 3 批快速測試，以及進度模型的載入修正

> 中文版。英文版為 `log/en/061_dir3_reproduced_smoke_fix.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-05（UTC+8）
- 前一份：LOG-060（`prereg-v55`）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：LOG-060 列出的所有內容；`runs/eval/rlog/dir3_confirm.txt`；`runs/b3/smoke/report.txt` 與快速測試的 log。
  - 尚未看過（因為還不存在）：T2 gate（`gate_n1` 自 12:00 起執行中）或第 3 批任何一項的結果。
  - 若 `runs/eval/gate/report.txt` 或 `runs/b3/smoke/prog_report.txt` 已存在，commit 指令拒絕執行。

---

## 1. 方向 3：重現（LOG-060，照登記）

| T3-TT s0，新回合（offset 7） | 對失敗的 AUC [90% bootstrap] |
|---|---|
| fs | **0.647** [0.491, 0.787] |
| sk | 0.613 [0.461, 0.756] |
| rk（對照） | 0.587 [0.409, 0.766] |
| pg | 0.597 [0.438, 0.749] |

- 計入 40 個回合，而不是 LOG-060 寫的約 44 個（偏離，照實報告）。
- **(D3-c) 成立**（0.647 ≥ 0.60）。**(D3-d) 成立**（+0.060 ≥ +0.05）。解讀：**在新回合上重現**。
- 描述性，合併 84 個回合：fs 0.634、rk 0.568。
- 它代表什麼、不代表什麼：當候選動作的真實結果偏離策略的想像時，這個回合較可能失敗。仍只有一個模型、一個種子，區間很寬；對照本身也高於 0.5，所以訊號有一部分並非來自想像的特定方向。這是關於「偵測麻煩」的主張，不是關於「在候選中挑選」，也不改變任何閘門。
- 後果（LOG-060 第 2 節）：第一輪搜尋（12/15）可以在條件 (a)–(e) 下登記一個使用此訊號的方法。

## 2. 第 3 批快速測試

- 七個訓練設定都完成 10 步並存檔（rc 0）：C 線、D 線（S_k 與隨機基底）、切斷梯度、方向 B、路線 B、m_invarrc 種子 1。
- 報告把每個開關都印成 None。原因：第 3 批的開關記錄在 `augur_train.json` 的 `"remedy"` 底下，而快速測試報告讀的是最上層。開關有生效：每個快速測試 log 都有對應的 LOG-059 行與損失（actinv_loss 與 invar_loss 約 0.001；twopath_z 用 S_k 時 0.011–0.027，用隨機基底時 0.001–0.002；prog_loss 0.23 → 0.12），`"remedy"` 記錄的值也正確。
- **prog:2 lookahead 失敗**（exit 1）。依程式判斷，原因相同：`load_for_eval` 從最上層讀 `prog`，所以評估時載入 checkpoint 沒有裝上進度頭。commit 指令會印出 `lerobot.log` 的錯誤行；若顯示是其他原因，會在進度模型訓練前（約 12/7）修好。

## 3. 修正（不改任何方法、規則或預測）

- `augur_foresight.load_for_eval` 先讀最上層的 `prog`，沒有的話再讀 `"remedy"` 底下的。
- `train_augur.py` 也把 `prog` 寫在 `augur_train.json` 的最上層。
- `batch3.py` 從 `"remedy"` 讀開關；`--smoke_prog` 只在現有的快速測試 checkpoint 上重跑 prog:2 lookahead。
- **`b3_smoke_prog`** 排在 commit 時正在執行的工作（`gate_n1`）之後、`gate_sel` 之前，約 5 分鐘。它寫入 `runs/b3/smoke/prog_report.txt`，不會擋住佇列。進度模型本身要在 C 線和 D 線之後（約 12/7）才訓練，所以它的閘門（12/8）會用修正後的載入方式。

## 4. 不變的部分

- 所有先前的預測、標準與規則；LOG-059 的每一項及其順序。
