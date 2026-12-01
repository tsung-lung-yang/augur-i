# LOG-041：凍結前的 oracle 前瞻先導實驗（探索性）；slot 1 移到凍結後

> 中文版。英文版為 `log/en/041_oracle_lookahead_pilot.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-02（UTC+8）
- 前一份：LOG-040（`prereg-v35`，commit b96a91f）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：LOG-040 列出的所有結果。
  - 還沒有結果：T0-C、`m_invarrc_t3tt_s0`、E1、d1_gate、所有路線 B 的工作、所有前瞻的工作。
  - 若 `runs/eval/pilot2/t0c_s0/plus/results.csv` 或 `runs/eval/la` 已存在，commit 指令會拒絕執行。
- 不變：
  - 所有登記的預測和規則；
  - 路線 C 的閘門和主張（LOG-022 第 2-4、2-5 節）；
  - 所有登記的評估：新選項未設定時一律關閉。

---

## 1. 目的與性質

Stage-1 的標題問：測試時的想像能不能作為推理發揮作用。這個先導實驗在凍結前，先看答案的**方向**。

它是**探索性**的，**不是** LOG-022 第 2-5 節登記的 R1–R4 檢驗：
- 那些檢驗需要一個學出來、能預測每個候選後果的預測器；這裡用模擬器本身當世界模型（oracle）；
- 樣本很小（每個條件約 44 個 episode）。

這個實驗的任何結果，都不能讓論文把任何方法稱為推理。登記的 oracle 閘門（LOG-022 第 2-4 節：完整 dev 清單、seed 0）仍然在凍結後執行。

## 2. 設計（`scripts/lookahead.py`）

- **策略：** T3-TT s0（`runs/train/pilot/t3_tt_s0`，30k 步）。
- **Episode：** dev 清單中，每個套件依計畫原本的順序每 10 行取 1 行（`eval_plan.py --every 10`），每個套件約 11 個；batch 等於每個套件的行數。
- **候選：** 每次產生新的動作區塊時，用專用產生器（種子 20261206，每次 rollout 開始時重設）抽 N 個雜訊各自獨立的候選區塊。想像的未來 z_hat 對 N 個候選都相同。
- **挑選：**
  - `fs:N`：每個子環境先存下模擬器狀態，執行候選 k 的前 10 個動作（1 秒，即 foresight 的時距），渲染結果，再恢復狀態。結果畫面的目標，用和訓練及條件分析相同的方式計算（`fs_targets.Targets.frame_target`，經過和 rollout 相同的觀測處理流程）。分數是登記的 foresight 誤差（餘弦距離，K 個 token 的平均），比較 z_hat 和這個目標。前瞻中達成任務的候選，分數記為 −1。執行分數最低的候選。
  - `med:N`：不做前瞻；執行 medoid 候選（在整個正規化動作區塊上，和其他候選的平均平方距離最小）。它代替策略自身的機率，因為 flow-matching 策略算不出機率。
  - `fs:1`：直接執行唯一的候選，也就是使用產生器雜訊的一般策略，等同在候選中隨機挑一個。
- **執行：** 選出的區塊照常進入動作佇列（n_action_steps 5）。前瞻使用原始的 LIBERO 環境（不經過 LeRobot 的 step，也不會自動重設）；每個子環境在真正執行前都會先恢復狀態。
- **恢復：** 只恢復模擬器狀態並不夠。恢復也包括求解器的暖啟動、夾爪的平滑指令、控制器的數值屬性，以及時間步。在我這邊用 LIBERO（robosuite 1.4、MuJoCo 3.2.6）檢查過：只恢復模擬器狀態，10 步後仍有 0.026 的差異；完整恢復後，做過三次前瞻的真實軌跡，和完全沒有前瞻的軌跡一模一樣（最大狀態差異為 0）。
- **條件：** 先跑冒煙測試 `la_smoke`（fs:2，libero_spatial 的前 2 個選中行，約 10 分鐘），再依序跑 `la_n1`（fs:1）、`la_fs4`（fs:4）、`la_med4`（med:4）、`la_fs2`（fs:2），最後是 `la_report`。

## 3. 讀數（`scripts/la_report.py`；不登記預測）

成功率是共同 episode 的平均；約 44 個 episode 太少，不適合用 7 軸平均的 Plus。每個讀數只報告「同方向」或「不是」。差異的 90% 區間約 ±15 分。

| 讀數 | 看的方向 | 對應（LOG-022 第 2-5 節） |
|---|---|---|
| R1-dir | n1 < fs2 < fs4 | R1 |
| R4-dir | fs4 > n1，而且 fs4 > med4 | R4 |
| R2-dir | (fs4 − n1) 在 LIBERO-10 + goal 上，大於在 object + spatial 上 | R2 |
| gate-dir | fs4 − n1 ≥ 3 | oracle 閘門（第 2-4 節） |

R3（多步前瞻）這次不做。

**在 Stage 1 的用法：**
- 如果 R1-dir、R4-dir 和 R2-dir 都是同方向，Stage 1 可以寫：一個探索性的 oracle 先導實驗指向這個方向，將在 Stage 2 檢驗；
- 否則就寫：先導實驗沒有顯示這個跡象；
- 不論哪一種，標題都維持問句。

## 4. 佇列

- **`slot1` 移到 `runs/queue/pilot2/deferred.jsonl`**（凍結後）。
  - 它的項目是 `m_invarrc_t3tr_s0` 的 seed 1，而這個模型登記的三個預測都不成立（LOG-039），對 Stage 1 的價值最低。
  - 它的定義保留，加回之前要先寫紀錄。
  - slot 的規則不變：第一個執行的 slot 依登記規則決定分配（現在是凍結後的 `slot2`）；`slot2` 執行第 2 項（`m_invar_t3tr_s1`）。
- **前瞻工作：** 插在 `eval_t0c_s0` 之後，讓問題在 2026-12-02 就能發現，並在凍結前修好。每個都只在 2026-12-03 18:00 前才開始（`scripts/la_guard.py`）。失敗或太晚開始的工作只寫下標記，不會卡住佇列。
- 預估 GPU 時間約 4–5 小時，而 `slot1` 空出約 17 小時。`m_invarrc_t3tt_s0` 和之後的工作會比 LOG-040 晚約 4–5 小時開始；12/4 的結果（d1_gate 的閉環有／無想像，或 `ttinv1slot`）仍然比 LOG-040 時更早開始。

## 5. 程式

- `eval_plan.py --every K`：預設為 1，行為不變。
- `eval_mixed.py`：設定 `AUGUR_LOOKAHEAD` 時，為每個子環境加上前瞻的方法並裝上挑選邏輯；所有登記的評估都不設定它。
- 新檔案：`lookahead.py`、`la_guard.py`、`make_la_jobs.py`、`la_report.py`。
- 在我這邊檢查過：
  - stub：挑選、medoid、`eval_plan.py --every`、報告，以及環境工廠能傳送到全新的 worker 程序；
  - LIBERO 本身：單一子環境的存檔、前瞻和恢復（第 2 節）。
- 沒有在這邊檢查到的：LeRobot 的 rollout 和 LIBERO-Plus 分支；冒煙測試會最先執行它們。
