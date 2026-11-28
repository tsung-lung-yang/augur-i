# LOG-010：LOG-008 第二份增補——條件分析、完美想像測試 O1、漂移與外觀敏感度 E1

> 中文版。英文版為 `log/en/010_analysis_addendum.md`，於同一 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-28（UTC+8）
- 前一份：LOG-009（在本 log 之前或同一個 commit 提交）
- 狀態聲明：提交本 log 時，第一輪正在執行，任何第一輪候選都尚未評估。以下分析都還沒跑。程式已做 CPU 測試（`scripts/test_p041b.py`），報告也已在合成檔案上測過。它們只使用既有的 stage-1 checkpoint。其中用到的 held-out 數字（E1 要對照的 held-out 分數）先前已經看過，因此屬探索性，並如此標示。
- 範圍：LOG-008 第 3 節和第 6-3 / 6-4 節承諾的三項分析，加上一次遮掉想像的評估（第 5 節）。預測的文字沿用 LOG-008，這裡只確定操作細節。

---

## 1. 佇列

`scripts/make_p041b_jobs.py` 寫出兩個檔案：
- `runs/queue/pilot2/p041b.jsonl` 插在 `video_t3_tt_s0` 之後；
- `runs/queue/pilot2/p041b_late.jsonl` 插在 `slot2` 之後。

| 工作 | 內容 | GPU 估計 |
|---|---|---|
| `cond_{t2,t3,t5}_tt_s0`、`cond_report` | 第 2 節 | 約 11–13 小時 |
| `o1_{t2,t3,t5}_tt_s0`、`o1_report` | 第 3 節 | 約 1.5 小時 |
| `e1_run`、`e1_report` | 第 4 節 | 約 1.5–3 小時 |
| `eval_ttoff_t3_tt_s0`（在 `slot2` 之後） | 第 5 節 | 約 3.5 小時 |

依目前估計，除了 `slot3`，全部在凍結（2026-12-04 18:00）前完成。

## 2. 條件分析（E3、E4；E8、E9 的分軸與分 suite 想像誤差）

### 2-1. 跑法

T2-TT、T3-TT、T5-TT seed 0 在 dev pilot 清單（LIBERO-Plus，與 pilot 相同的回合和 seed，batch 8）上用 `eval_plan.py --fs_log` 重新評估。

分析用的 hook（`augur_foresight.ZHAT_HOOK`、`scripts/fs_log.py`）在每次產生動作 chunk 時（每 5 個環境步）記錄想像的未來。hook 原樣傳回想像，目標計算也不使用亂數，所以回合的過程應該和不記錄時相同。報告會列出與 pilot TT 結果的一致率作為檢查。

### 2-2. 想像誤差

量測方式照登記的 `foresight_error`：每個樣本的餘弦距離，再對 4 個 token 取平均。第 s 步那次呼叫的誤差，對照的是第 s + 10 步看到的畫面的目標。資料是 10 fps，每個環境步對應一格畫面，所以第 s + 10 步就是 1 秒後。只有在回合結束前看到該畫面的呼叫才計入。

目標從 policy 看到的畫面計算（`scripts/fs_targets.py`），定義與訓練時相同：
- **t3：** 經過帶 EMA LoRA 的 VLM 文字層。評估用的 checkpoint 已經把線上 LoRA 合併進權重，所以每個投影會暫時換成 W0 + s·B_ema·A_ema（取自 `augur_lora.safetensors`）。CPU 測試會把它和訓練時的目標比對。
- **t2：** DINOv2。
- **t5：** 第 s 格到第 s + 10 格的 RAFT-small 光流，以 float32 計算。

policy 的主畫面是 512 px、範圍 [−1, 1]。用於 DINOv2 和 RAFT 前，先轉回 [0, 1] 並縮到 256 px（抗鋸齒）。這個縮放是與快取流程唯一的差別。

### 2-3. 回合層級的預測指標

- `err_all`：所有計入呼叫的平均。
- `err_early`：前 4 次計入呼叫（前 2 秒）的平均。

**主要指標是 err_early。** 失敗的回合可能偏離示範狀態，之後才開始想像不準，這會讓 err_all 有一部分是失敗的結果而不是原因。早期誤差較不受這個影響。

### 2-4. 結果項目

全部為探索性（一個 seed，dev）：
- **E3 (a)：** 初始狀態軸減去其他軸（err_early），附 bootstrap 95% 區間與該軸的排名。區間高於 0 才算「成立」。
- **E3 (b)：** 在初始狀態軸內，以 err_early 中位數切成兩半。若高誤差那一半「TT 失敗而同一回合 TR 成功」的比例較高，就算成立。TR 取自 pilot 的 dev 結果（T3、T5）。**T2 沒有 dev 的 TR 結果**，所以 T2 只顯示與 T0 dev seed 的比較。
- **E3 (c)：** 依回合開始後的環境步分段看誤差：[0, 20)、[20, 40)、[40, 80)、[80, 160)、[160, 結束)。
- **E4：** 在 err_early 最低的一半（所有軸）中，TT − TR 的成功率差，附 bootstrap 95% 區間。估計值 ≥ −1 點才算成立。同時列出誤差最高的一半，以及與 T0 平均的比較。
- **分軸、分 suite 的誤差表**（E8、E9），以及成功與失敗回合的 err_early 對照。

### 2-5. 假設

- 一個環境步對應一格資料畫面：LeRobot 的 LIBERO 資料與環境步頻相同。
- 同一個 suite 的 rollout 依序執行，這是 LeRobot 一次一個任務的預設。檔案以 eval_mixed 的 chunk 命名，對應 results.csv 的 `chunk`、`slot` 欄位。

若無法從 rollout 讀到回合結束的位置，所有已看到未來畫面的呼叫都計入。報告會列出沒有記錄的回合數。

## 3. 完美想像測試 O1（`scripts/o1_test.py`；LOG-008 第 6-4 節）

### 3-1. 設定

- **資料列：** 從 LOG-005 每 50 個取 1 個的驗證回合（episode 編號 % 50 == 0，seed 20261128）中，取 2,048 個有 1 秒後未來的資料列。
- **修正 LOG-008 的說法：** 這些回合只在**前瞻預訓練**時被排除，policy 微調（lerobot/libero 全部回合）看過它們。所以 O1 量的是「在 policy 訓練過的示範狀態上，準確想像有多少價值」。這個設定對所有條件同樣偏樂觀。
- **模型：** T2-TT、T3-TT、T5-TT seed 0。
- **四種條件，** 每個資料列都用同一組固定雜訊：
  - own：模型自己的想像；
  - true：快取的真實未來目標，算法與訓練完全相同（t3 同第 2 節，用 EMA LoRA）；
  - shuffled：同一批中另一個回合的資料列的自身想像；
  - off：遮掉條件 token（`AUGUR_TT_OFF`；探索性，此處新增）。

### 3-2. 量測與預測

量測：正規化動作空間中的動作 MSE，分兩種：完整 50 步 chunk（只算非填補步，為主要量測）和前 5 步（實際執行的部分）。用官方 LIBERO 的指令對 suite 表分 suite 報告。也報告想像誤差（own 對 true）。

預測同 LOG-008 第 6-4 節：
- (a) T2 與 T3 的 true 比 own 低至少 10%；
- (b) 增益在 LIBERO-goal 最大；
- (c) own 比 shuffled 好。

T5 也會報告，但不列入 (a)。

## 4. 漂移與外觀敏感度 E1（`scripts/e1_drift.py`；LOG-008 第 3 節）

### 4-1. 輸入

- **模型：** stage-1 的 24 個模型（8 種條件 × seed 0–2，30k 步）。
- **畫面：** 一組固定的 512 個驗證回合資料列。
- **視角：** 三種外觀視角，用固定 seed 一次產生，所有模型共用；兩個相機套用同一種視角：
  - `AUGUR_INVAR` 的顏色抖動；
  - RandConv；
  - 標準差 0.03 的高斯雜訊。

### 4-2. 量測

- **漂移** = 1 − 該模型前綴特徵與各個 T0 seed（不含自己）前綴特徵的線性 CKA 平均。前綴特徵取 VLM 最後一層、對有效前綴 token 取平均，並排除前瞻 query。T0 seed 彼此之間的 CKA 會列出，作為雜訊水準。
- **fsens** = 對各視角平均的 1 − cos(原特徵, 該視角特徵)。
- **asens** = 對各視角平均的原畫面與該視角之間的動作 chunk MSE（同一組固定雜訊）。

### 4-3. 結果項目

- **E1 預測：** 在 24 個模型上，計算漂移、fsens、asens 分別與 held-out Plus 7 軸平均、外觀族群平均的 Spearman 相關，附單尾置換檢定 p 值；預測為負相關。
- T3-R s0 是否名列最漂移或最敏感的前 3 名。
- seed 0 × 預訓練對照表：探索性，就是 LOG-008 第 2b 節提到的檢查。

held-out 分數在本 log 之前已經看過，因此所有 E1 結果都屬探索性。

## 5. 遮掉想像的評估（`eval_ttoff_t3_tt_s0`；探索性，此處新增）

同一個 T3-TT seed 0 模型，在 dev 清單上遮掉條件 token 評估（`AUGUR_TT_OFF=1`）。在 `pilot2_report.py` 中顯示為 `ttoff_t3_tt_s0`。

問題：TT 模型本身拿掉想像會不會比較好？如果會，傷害就來自測試時想像餵給動作專家的內容，而不只是訓練對權重造成的改變。這會支持加閘門的 D 線方向。

注意：這個模型訓練時一直有條件 token，所以遮掉本身也是一種分布偏移。它不是候選方法，也不適用晉級規則。

## 6. 提交前必須通過的測試

`scripts/test_p041b.py`（CPU）：
- **記錄對齊：** 一次呼叫的誤差對應到兩次呼叫後的畫面，最後幾次為 NaN，檔案有寫出。
- **EmaMerged：** 交換後的權重是 W0 + s·B_ema·A_ema，之後會還原。
- **hook 原樣傳回 z_hat：** 動作完全相同，所以記錄不會改變動作。
- **替換 z_hat：** 會改變 TT 的動作、不改變 TR 的動作；`AUGUR_TT_OFF` 會改變 TT 的動作。
- **t3 目標：** 合併後的 checkpoint 加上交換，等於訓練時的 EMA 目標；不交換則等於線上目標。

因為 `augur_foresight.py` 的改動（`ZHAT_HOOK`，預設為 None）碰到 `sample_actions`，`test_finetune_foresight.py` 和 `test_remedies.py` 也必須仍然通過。三個測試都印出 ALL OK 才提交本 log。
