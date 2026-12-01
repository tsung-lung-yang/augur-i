# LOG-040：TT 模型的分布內檢查移到凍結後；凍結後的順序；舊工作暫存；登記路線 B 方向檢查

> 中文版。英文版為 `log/en/040_queue_after_freeze_pathb.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-01（UTC+8）
- 前一份：LOG-039（`prereg-v34`，commit fcd9d7c）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：LOG-039 列出的所有結果，加上：
    - `train_t0c_s0` 的訓練進度：23:10 時 55%，1.81 s/step；
    - 待跑工作的清單（55 個）；
    - slot 分配的預覽：m_invarrc_t3tr_s1、m_invar_t3tr_s1、c5_dose_t3tr_s0、c6_horizon_t3tt_s0。
  - 還沒有結果：T0-C、`m_invarrc_t3tt_s0`、E1、slot 1、d1_gate、所有路線 B 的工作。
  - 若 `runs/eval/pilot2/t0c_s0/plus/results.csv` 或 `runs/pathb` 已存在，commit 指令會拒絕執行。
- 不變：
  - 本紀錄之前登記的所有預測和規則，但 LOG-029 第 5 節的順序除外（見下方第 5 節）；
  - 凍結規則（LOG-022）；
  - 凍結前的所有工作，但第 1 節的移動除外。

---

## 1. 凍結前：TT 模型的分布內檢查移到凍結後

- 有影像增強的訓練約 1.8 s/step：
  - GPU 上只有這個佇列（`nvidia-smi`）；
  - 筆電 GPU 已經到 80 W 的功耗上限。
- 照這個速度，d1_gate 的閉環有／無想像結果（LOG-035、LOG-036）和 `ttinv1slot`（LOG-034）會在 2026-12-04 18:00 之後才結束。
- 因此 `indist_t2_tt_s0`、`indist_t3_tt_s0`、`indist_t5_tt_s0` 和 `indist_report`（約 3 小時）移到 `pathb_report` 之後（第 2 節）。
- 帶有 E1-k（LOG-039）的 `e1_run` 和 `e1_report`，現在緊接在 `s5_report3` 之後。
- 即使如此，12/4 的這些結果仍可能接近凍結才結束；凍結後才結束的，照 LOG-035 報告為凍結後結果。

## 2. 凍結後的順序

在 `d1gate_off_report` 之後：

1. **`slot2`**：依 slot 的登記分配（LOG-033），這是 `m_invar_t3tr_s1`，也就是外觀預測成立的那個 C 線候選方法的 seed 1。它是方法搜尋（LOG-038）的第一個工作。
2. `dslot2`：d1_gate 的 seed 1，只有在 seed 0 比 T0 的 dev 平均高 ≥ +3 時才跑（LOG-017）；否則記錄為未執行。
3. `indist_m_invar_t3tr_s0`、`indist_m_invarrc_t3tr_s0`、`indist_invar_report`（LOG-034）。
4. **路線 B 方向檢查**（第 4 節）：`pathb_basis_t3tt_s0`、`eval_pathb_sk_t3tt_s0`、`eval_pathb_rand_t3tt_s0`、`pathb_report`。
5. `indist_t2_tt_s0`、`indist_t3_tt_s0`、`indist_t5_tt_s0`、`indist_report`（第 1 節）。
6. 第 2 批，在 2026-12-03 執行前登記：路線 C 的 oracle 測試、W1，以及依 E1-k 選出的第一輪 C 線方法。

## 3. 暫存的工作

以下工作從佇列檔移出，定義保留在 `runs/queue/pilot2/deferred.jsonl`，沒有任何一個被刪除。任何一個要加回，都必須在執行前先寫紀錄。

| 工作 | 理由 |
|---|---|
| `train_m_drift_t3tr_s0`、`eval_m_drift_t3tr_s0` | 目前沒有支持漂移的診斷。如果 E1 顯示漂移能預測分數，就加回 |
| `train_m_detach_t3tt_s0`、`eval_m_detach_t3tt_s0` | D 線第一輪的候選方法。如果有診斷支持，就以搜尋輪次的形式加回 |
| `slot2early`、`t0c1slot`、`cslot1`、`cslot2`、`c4slot1`、`c4slot2`、`o2s1slot`、`o2_report_s1` | 帶凍結檢查的條件 slot，凍結後執行也只會記錄為未執行。O2 seed 1（LOG-029 第 5 節第 4 項）暫存，見第 5 節 |
| `video_t3_tr_s0`、`video_t3_tt_s0` | 只用於圖片，Stage 1 不需要 |
| `t5slot`、`w_sim`、12 個 `make_w_*` 和 `eval_w_*` 工作 | 權重空間候選方法和 T5 的附加工作，和目前的證據無關 |
| `slot3` | 它的項目是 `c5_dose_t3tr_s0` 和 `c6_horizon_t3tt_s0`（原因圖的檢驗）。如果有診斷支持，就以搜尋輪次的形式加回 |

## 4. 路線 B 方向檢查的實作（LOG-027 第 5 節；S_k 來自 LOG-037 第 4 節）

LOG-027 登記了閘門，並寫明確切的實作會在寫好時、執行前登記。實作如下：

- **模型：** T3-TT s0（`runs/train/pilot/t3_tt_s0`，30k 步）。
- **S_k：**
  - 和 S4k 相同的算法（`s4_projection.py --basis jac`）：256 行 × 4 個 VJP 探針；
  - 取動作對想像未來的 Jacobian 的前 10 個右奇異方向；
  - 存到 `runs/pathb/t3_tt_s0/basis.npy`。
- **偏移：**
  - 動作專家每次被呼叫時，每個樣本的想像未來都沿一個單位方向移動相同的範數 s；方向由專用的產生器（種子 20261205）對每個樣本各抽一次；
  - **sk** 條件：方向是 S_k 各列的高斯線性組合，再正規化；
  - **rand** 條件：整個空間中均勻隨機的單位方向。
  - 掛鉤：`augur_foresight.py` 中的 `AUGUR_ZDIR`、`AUGUR_ZDIR_SIZE`、`AUGUR_ZDIR_MODE`。未設定時關閉，只用於分析。
- **大小 s：**
  - 在兩次閉環評估之前離線決定（`s4_projection.py --calib`）；
  - 取 sk 偏移讓離線動作 MSE 平均（256 個驗證行，乾淨影像）增加 5% 的大小；
  - 在平均想像範數的 0.001 到 2.048 倍的網格上，以 log–log 內插讀出；
  - 寫入 `runs/pathb/t3_tt_s0/calib.json`。
- **閉環：** dev 清單，batch 8，和所有 dev 評估相同的計畫。
- **閘門（LOG-027 第 5 節，不變）：** 只有 Plus(rand) − Plus(sk) ≥ 3，路線 B 的訓練方法才進行。`pathb_report.py` 另外以描述性方式報告配對 bootstrap 區間，以及兩個條件各自相對於未偏移 T3-TT s0 的差距。
- **改動的檢查：** 新選項關閉時，`s4_projection.py` 在測試資料上產生的 S4 和 S4k 輸出逐字相同。

## 5. 凍結後最初幾項檢查的順序（取代 LOG-029 第 5 節）

- LOG-029 第 5 節把第一週排成：路線 C oracle 測試 → 路線 B 方向檢查 → W1 → O2 seed 1。
- 現在的順序：`m_invar` 的 seed 1（LOG-038）→ 路線 B 方向檢查 → 第 2 批（路線 C oracle 測試、W1、第一輪 C 線方法）。
- O2 seed 1 暫存（第 3 節）。
- 理由：
  - LOG-038 的方法搜尋，從唯一一個外觀預測成立的候選方法開始；
  - 這幾項檢查中，只有路線 B 的程式已經寫好；
  - oracle 測試和 W1 在 2026-12-03 寫好並登記。
- A2 仍然以 W1 為閘門（LOG-029）。

## 6. 新方法預測的粒度

搜尋期（LOG-038）登記的每個方法，預測只登記到類別層次：外觀類、幾何類、整體。單一軸的模式只作描述性報告。

理由：60 個 episode 的單軸差異，95% 區間約 ±15 分（LOG-039 第 1 節），太寬，無法檢驗單軸的預測。
