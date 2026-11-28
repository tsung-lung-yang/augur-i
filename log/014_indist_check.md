# LOG-014：TT 模型的分布內檢查；O1 因執行環境錯誤而重跑

> 中文版。英文版為 `log/en/014_indist_check.md`，於同一 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-29（UTC+8）
- 前一份：LOG-013（`prereg-v8`，commit e72c696）
- 狀態聲明。提交本 log 時：
  - 三個候選的 CPU 測試已通過（`runs/tests/test_candidates.ok`）。
  - 拿掉指令測試已經完成，預測不成立：拿掉指令後所有模型都掉到接近 0，T0 也一樣。這個結果與 LOG-009 第 4 節一起報告。
  - 條件分析正在進行。
  - O1、E1、候選時段和第一輪都還沒有任何結果。
  - 本 log 登記的檢查要用 TT 模型在原版 LIBERO 上的新評估，這些都還沒跑。它要比較的 TR 和 T0 數字，是拿掉指令測試中「真實指令」那一組，已經看過：goal + spatial 上 TR s0 是 82–84，T0 是 79。

---

## 1. O1 重跑（只是執行層面，不改任何定義）

2026-11-28 23:11，三個 O1 工作一啟動就停止。原因是載入資料集的 metadata（`LeRobotDatasetMetadata`）時，會向 Hub 查詢資料集版本，但這些工作設成了 `HF_HUB_OFFLINE=1`。訓練工作用 `env -u HF_HUB_OFFLINE` 避開了這個問題。

修正方式：
- O1 以 `o1r_{t2,t3,t5}_tt_s0` 和 `o1r_report` 重跑，指令相同，只是在 `env -u HF_HUB_OFFLINE` 之下執行。這些工作插在 `cond_t2_tt_s0` 之後，所以會在 `choose_candidate` 之前完成。
- `e1_run` 用同樣的方式載入資料集，在它執行前也做了同樣的修改。

分析本身沒有任何改變。

## 2. 分布內檢查（探索性；用來支持 C4 的解讀）

### 2-1. 問題

沒有任何變化時，TT 模型的想像準不準？模型本身會不會受害？如果想像是準的、模型也沒有受害，那麼在 LIBERO-Plus 上看到的傷害，就是來自變化情境下的想像（C4，LOG-008 第 9 節），而不是 TT 本身。

條件分析只在 LIBERO-Plus 上量想像誤差，沒有「沒有變化時」的對照。

### 2-2. 跑法

T2-TT、T3-TT、T5-TT seed 0 在原版 LIBERO 的 goal 和 spatial 上評估：10 個任務 × 5 個初始狀態，用真實指令。回合和設定都與拿掉指令測試相同。

同時記錄想像誤差（`eval_lang_removal.py --modes real --fs_log`），記錄程式與量測方式都和 LOG-010 第 2 節相同。結果放在 `runs/eval/indist/<t>_tt_s0`，報告程式是 `scripts/indist_report.py`。

### 2-3. 預測

全部是探索性的：一個 seed，每個模型 100 回合。
- **(a)** 在原版 goal + spatial 上，TT − TR 的成功率差 ≥ −5 點，三個目標中至少兩個成立。TR 用拿掉指令測試中的真實指令結果。
- **(b)** 原版上的 err_early 低於 LIBERO-Plus dev 上相同 suite（goal + spatial）的 err_early。三個目標中至少兩個成立，而且差值的 bootstrap 95% 區間要低於 0。
- **(b')** 同上，但改成和這些 suite 的初始狀態軸比較。

### 2-4. 用途

這項檢查**不**進入 LOG-011 的選擇規則。它排在候選時段（`cslot1`、`cslot2`）之後、E1 之前，與條件分析一起報告。

## 3. 提交前已完成的檢查

報告程式已在合成檔案上跑過，資料包括原版和 LIBERO-Plus 的記錄，以及拿掉指令測試的結果列。`eval_lang_removal.py` 新增的「只跑真實指令」模式和記錄開關都能編譯，預設行為（兩種模式、不記錄）不變。
