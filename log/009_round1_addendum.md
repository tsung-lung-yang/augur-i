# LOG-009：LOG-008 增補——空出時段、D 線第 1 版、因果地圖測試、T0-C、指令測試與佇列變更

> 中文版。英文版為 `log/en/009_round1_addendum.md`，於同一 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-28（UTC+8）
- 前一份：LOG-008（`prereg-v4`，commit f7be93d）
- 狀態聲明：提交本 log 時，第一輪（LOG-008 第 6 節）正在執行。`log008_committed` 檢查已通過，`eval_t0_s2_dev` 已開始。**任何第一輪候選都尚未評估、也未被看過。**本 log 登記的內容都尚未訓練或評估；程式只做過 CPU 測試（`scripts/test_remedies.py`）和合成結果檔測試。
- 範圍：這是 LOG-008 第 6-3、6-4 節要求的增補。它登記第一輪之後、Stage-1 凍結（2026-12-04 18:00）之前所有要跑的項目的程式、定義與順序。條件分析、完美想像測試（O1）以及漂移與外觀敏感度分析（E1）放在第二份增補（LOG-010），在它們開始前提交。

---

## 1. 佇列變更

1. **執行器在每個工作開始前重新讀取佇列檔**（`scripts/run_queue.py`）。插入檔案的工作會依檔案順序執行，不必中斷正在跑的工作。
   - `scripts/queue_insert.py` 把工作插在指定工作之後。它會保留備份，拒絕重複的名稱，也拒絕排在後面的依賴。
   - `scripts/restart_runner.sh` 用新執行器取代舊執行器（舊的只讀一次檔案）。它等到工作交界處，停止舊執行器和剛開始的那個工作（只損失幾秒），並把該工作的嘗試次數歸零，讓它像新工作一樣重新開始。切換前一刻先停止 autopilot 看門狗，切換後再啟動，避免它另外啟動第二個執行器。只用一次。
2. **新工作**（`scripts/make_p041a_jobs.py` 寫出 `runs/queue/pilot2/p041a.jsonl`）插在 `eval_m_invarrc_t3tr_s0` 之後，順序如下：

| 工作 | 內容 | GPU 估計 |
|---|---|---|
| `slot1` | 空出時段 1（第 2 節） | 約 13 小時 |
| `lang_*`（4 個）、`lang_report` | 拿掉指令測試（第 4 節） | 約 5 小時 |
| `video_t3_tr_s0`、`video_t3_tt_s0` | 示意影片（第 5 節） | 約 0.3 小時 |
| `train_t0c_s0`、`eval_t0c_s0` | T0-C，seed 0，dev（第 3-4 節） | 約 13 小時 |
| `slot2`、`slot3` | 空出時段 2、3 | 各約 13 小時 |

   LOG-010 會把條件分析、O1 和 E1 插在影片之後。依目前估計，`slot3` 會在凍結之後才結束。凍結後才完成的項目，在 Stage-1 論文中報告為尚未取得，之後再使用（LOG-008 第 5 節：全部報告）。

## 2. 空出時段的分配（`scripts/decide_round1.py`）

### 2-1. 何時決定、依據什麼決定

第一個執行的時段工作（`slot1`，緊接在第一輪最後一個評估之後）用當時已有的結果**只決定一次**，存成 `runs/pilot2/allocation.json`。`slot2`、`slot3` 原樣沿用。當時仍缺的第一輪結果（例如某工作失敗）會列在檔案中，不會等待。

### 2-2. 輸入

- **規則 1：** 每個第一輪候選在 dev 上 seed 0 的 Plus 7 軸平均，減去 T0 各 dev seed（0、1、2）的平均，在共同的回合上計算。這和 `scripts/pilot2_report.py` 顯示的數字相同。
- **規則 2：** 在 held-out 上計算：
  - T2 / T3 / T5 × seed 0–2 的運氣校正後超額平均（定義同 `d_line_diag.py` 第 2 節）；
  - 同目標各 seed 配對中，TT 勝出一致性 p < 0.05 的比例。虛無分布是軸內洗牌 1,000 次，同 `d_line_diag.py` 第 3 節。若配對中某個 seed 沒有任何 TT 獨勝，該配對算不一致。

### 2-3. 優先順序

LOG-008 第 6-3 節的規則解讀為三個時段之間的優先順序：前面規則沒用完的時段，交給後面的規則。

1. 每個 seed 0 ≥ +3 的候選做 seed 1 複製，最好的先：
   - 權重空間插值：用 seed 1 的 checkpoint 做相同插值（T3-TR s1 或 T3-R s1，配 T0 s1）；
   - 訓練型補救：相同開關，加 `--seed=1`；
   - 漂移補救在 seed 1 時以 T3-TR s1 的 LoRA 為參考；
   - checkpoint 平均與 seed soup 沒有 seed 1 版本，略過。
2. 若平均超額 > +2，且至少一半配對一致：`d1_gate_t3tt_s0`。
3. `c5_dose_t3tr_s0`，然後 `c6_horizon_t3tt_s0`。

LOG-008 第 6-3 節最後一項（依 E1 設計的 C 線版本）要等 E1 分析完才能定義。它會在 LOG-010 或之後登記，並以獨立工作加進佇列。沒有分配到項目的時段會寫下「nothing allocated」後結束。

### 2-4. 執行

每個項目用 LOG-004/005 的訓練配方：
- S = 30,000 步；
- 從 `runs/pretrain/t3_hr_s0` 初始化；
- 輸出在 `runs/train/pilot2/<項目>`。

接著在 dev pilot 清單（LIBERO-Plus）上評估，輸出在 `runs/eval/pilot2/<項目>/plus`。時段失敗後可以續跑：已完成的訓練或評估不重做，未完成的移到旁邊。

### 2-5. 晉級

seed 0 → seed 1 → 晉級的規則不變（LOG-008 第 5 節）。`pilot2_report.py` 現在：
- 顯示 seed 1 的列；
- 只有兩個 seed 平均 ≥ +3、且每個 seed ≥ +1（都對 T0 平均）時，才標記 ADVANCED。

## 3. 新版本的定義

### 3-1. `d1_gate_t3tt_s0`：D 線第 1 版（定義見 LOG-008 第 6-4 節；現在登記實作）

- `AUGUR_GATE=1`：TT 的條件 token 乘上一個可學習的純量 g，初始為 0。g 存在 `augur.safetensors`，`augur_train.json` 記錄 `gated`。
- `AUGUR_COND_DROPOUT=0.5`：訓練時，每個樣本的條件 token 以 0.5 的機率**從注意力中遮掉**（pad mask），不只是設為零。被遮掉的樣本，動作專家看到的正好是 TR 的排列。CPU 測試檢查：p = 1 時，動作損失等於同一模型在 TR 排列下的損失。評估時不做 dropout。
- **注意事項（修正 LOG-008 第 6-4 節的說法）：** g = 0 時 token 為零，但仍佔注意力位置。零 token 的 key 和 value 為零（沒有 bias），但仍分走 softmax 的權重，也會位移 position id。所以第 0 步的動作接近 TR 起點，但**不完全相同**。只有被遮掉（dropout）的樣本才是完全的 TR 排列。
- **僅供分析的評估開關：** `AUGUR_TT_OFF=1` 遮掉所有樣本的條件 token，得到同一模型不用想像的版本。用於條件分析（LOG-010）。登記的結果一律用預設（想像開啟）。
- 其他設定同 T3-TT：`t3_hr` 預訓練，seed 0。預測同 LOG-008 第 6-4 節。

### 3-2. `c5_dose_t3tr_s0`：C5 劑量測試（LOG-008 第 9 節）

T3-TR，`AUGUR_LAMBDA=0.03`（原為 0.1），其餘不變。預測（LOG-008 第 9 節）：若劑量太高，整體會比 T3-TR s0 好，幾何族群受的傷害也較小。

### 3-3. `c6_horizon_t3tt_s0`：C6 預測時間測試（LOG-008 第 9 節）

T3-TT，`AUGUR_HORIZON=5`（0.5 秒，原為 1 秒），其餘不變。
- 5 格的未來索引由 `scripts/make_horizon_cache.py` 從登記的 10 格索引精確推出，不需讀取資料集：
  - 若回合還有至少 10 格，future5 = i + 5；
  - 否則 future5 = min(i + 5, future10)，valid5 = (i + 5 ≤ future10)。
- 已和直接用回合邊界建立的索引比對，結果完全相同。
- T3 目標從逐格快取的新索引位置讀取，只有索引改變。T5 不支援，因為光流只快取了 1 秒的配對。
- 若索引檔不存在，時段工作會在訓練前先建立。
- 預測（LOG-008 第 9 節）：若 1 秒太遠、想像不準，則初始狀態軸受的傷害會比 T3-TT s0 小。

### 3-4. `t0c_s0`：dev 清單上的 T0-C（tier 2 的對照；LOG-003 第 5 節）

- `AUGUR_T0C=1.0`，沒有前瞻目標。把批次前半的另一個抖動視角（與 `AUGUR_INVAR` 相同的視角）送進 VLM 前綴。損失加上 0.1 × w × mean(1 − cos)，cos 是它的前綴隱藏狀態與訓練視角前綴隱藏狀態（停止梯度）之間的值，只算有效的前綴 token。
- **與 LOG-003 的偏離：** LOG-003 的定義還要求兩個視角的動作預測一致。這個版本只有表徵部分。它是 dev 上的篩選對照，用來看單純的一致性損失在 dev 上會讓 T0 改變多少。
- held-out 最終確認時用的 T0-C 完全依 LOG-003，包含動作一致性。它會在那次確認之前實作並登記。
- 凡是顯示 `t0c_s0` 的地方都會註明這項偏離。

## 4. 拿掉指令測試（E7 (c)、E9；`scripts/eval_lang_removal.py`、`scripts/lang_report.py`）

- **模型**（seed 0，30k 步）：T0、T2-TR、T3-TR、T5-TR。
- **資料：** 原版 LIBERO goal 和 spatial，全部 10 個任務，每個任務 5 個初始狀態。這些是訓練時看過的任務，不是 held-out 評估。
- **跑法：** 每個回合跑兩次：一次用真實指令，一次透過 `AUGUR_DIAG_LANG` 改成「complete the task」。其他設定照登記：256 px、n_action_steps 5、bf16、seed 1000。
- **量測：** 成功率下降 = 真實 − 空白，分 suite 及兩者合計。
- **預測：** 三個前瞻模型中至少兩個的下降比 T0 少至少 10 點（前瞻模型較不依賴指令），分 suite 及兩者合計檢查。
- **狀態：** 探索性（一個 seed，每個 suite 與模式 50 回合），只用來定方向。`eval_mixed.py` 的回合排序（結果按 chunk 而非按任務回報）已處理。

## 5. 示意影片

T3-TR s0 和 T3-TT s0 在 dev pilot 清單上跑，只跑初始狀態軸和相機軸，每個 suite 最多 10 回合，影片存到 `runs/eval/videos/`。只用於說明（論文圖和補充材料），不是結果，其成功率也不當作結果報告。

## 6. D 線診斷的對照（`d_line_diag.py` 第 3b 節，LOG-008 第 6-4 節承諾的項目）

每個目標在有序 seed 配對 (a, b) 上比較兩個 phi：
- seed a 的 TT 勝出與 seed b 的 TT 勝出之間的平均 phi；
- seed a 的 TT 勝出與 seed b 上「T0 勝過同一 TR」（T0 成功而 X-TR seed b 失敗）之間的平均 phi。

若 TT 勝出跨 seed 重疊只是因為有些回合本來就在成敗邊緣，兩者會相近。前者比後者高超過 0.03 時，輸出「TT-specific」。此項為探索性，與 LOG-008 第 4 節一起報告。

## 7. 提交前必須完成的測試與檢查

- `scripts/test_remedies.py`（CPU）新增檢查：
  - 閘門：初始化時 token 完全為零，g 有梯度，g 能存檔並重新載入；
  - dropout：保留遮罩只在訓練時出現，保留比例約為 1 − p，p = 1 時動作損失等於 TR 排列；
  - `AUGUR_TT_OFF` 遮掉所有樣本；
  - T0-C：損失 = 動作損失 + 0.1 × w × 記錄值，LoRA 梯度改變，設定有記錄；
  - 預測時間：設為 5 時讀 `_h5` 檔，預設時讀登記的檔案。
- 登記的路徑（不設任何開關）不變：`scripts/test_finetune_foresight.py` 必須仍然通過。
- `decide_round1.py` 已在合成結果檔上跑過：規則 1（一個候選 +7.3）先給出它的 seed 1 複製；沒有候選也沒有 D 線訊號時，給出 C5、C6。它產生的指令已和 `make_pilot2_queue.py` 對照過。
- 合併後的佇列通過 `run_queue.py --dry_run`。

只有兩個 CPU 測試在訓練機上都印出 ALL OK，才提交本 log。
