# LOG-053：oracle gate 和 W1/W2 的實作；官方 checkpoint 比對；三個 C 線新項目、SO-101 真機方向檢驗和成本量測，在 Stage 1 前登記

> 中文版。英文版是 `log/en/053_gate_w1_official_cline_realrobot_cost.md`，在同一個 commit 提交；兩者不同時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-04（UTC+8）
- 上一份：LOG-052（`prereg-v47`，commit e1899ed）
- 狀態聲明。提交本 log 時：
  - 已看過：LOG-052 列的全部；第 7 節的訓練時間。O1-k 報告可能已經存在，本 log 沒有任何內容依賴它。
  - 沒看過，因為還不存在：任何前瞻讀數報告、選尺結果（`choice.json`）、新回合確認、d1_gate、下面各工作的任何結果。
  - 若 `runs/eval/la2/report.txt` 或 `runs/eval/la2/confirm/choice.json` 已存在，commit 指令會拒絕執行。
- 不變：之前所有的預測、準則和規則。LOG-040 原本計畫在 2026-12-03 登記 oracle gate 和 W1，LOG-050 已記錄改到今天；本 log 就是那份登記。它在任何讀數之前提交，所以 gate 的實作在知道選哪把尺之前就固定了。

## 1. oracle gate（`scripts/oracle_gate.py`）

- **尺。** 就是 `la_confirm.py --decide` 依 LOG-051 規則寫進 `runs/eval/la2/confirm/choice.json` 的那一組：checkpoint、前瞻設定（`fs:4`、`fs:8` 或 `sk:4`）和環境變數。
- **挑選。** 用這一組在完整 dev 清單上跑（評估計畫 phase "pilot"，每一列都跑，batch 10）。
- **對照。** 同一個 checkpoint 用 `fs:1`：從同一個專用亂數產生器抽一個候選。挑選時的 N 個候選也是從同一個產生器獨立抽出的，所以這等於從中隨機挑一個（LOG-022 登記的隨機對照）。
- **門檻（LOG-022，不變）。** 在完整 dev 清單上，success(sel) − success(n1) ≥ +3 分（以回合平均）。
- **另外報告：**
  - **登記項：**扣掉用來選尺的 44 個先導回合（每 10 列的第 0 列）之後的同一差值。兩種讀法的通過與否不一致時，論文兩者都報告，並稱之為「對選擇敏感」。
  - **描述性：**再扣掉新回合確認用的回合（第 5 列）的差值、七類平均，以及配對 bootstrap 90% 區間。
- **成本。** n1 約 4 小時；挑選在 N = 4 時約 11 小時，N = 8 時約 23 小時。

## 2. W1 和 W2（`fs_log.py` 加 `AUGUR_SWE_BASIS`，`scripts/w1_report.py`）

- **執行。** T3-TT s0 在 dev 清單上跑一次閉環，依 LOG-010 記錄（`--fs_log`）。
  - 設定 `AUGUR_SWE_BASIS=runs/pathb/t3_tt_s0/basis.npy` 時，每次呼叫也記錄 SWE：S_k 內的誤差，`lookahead.sk_error`。它和 `sk` 尺是同一個量：想像和目標各自逐 token 正規化後，兩者之差投影到 S_k 的平方長度。
  - 沒設這個變數時，`fs_log.py` 的行為和以前完全一樣。
- **每個回合。** err_early 和 swe_early 都是前 4 次「1 秒後的未來在回合結束前已看到」的呼叫的平均，和 `cond_report.py` 相同。
- **W1（LOG-029，不變）。** AUC(swe_early) − AUC(err_early) ≥ 0.05。AUC 是「失敗回合的分數高於成功回合」的機率，平手算 1/2。配對 bootstrap 90% 區間只作描述。
- **W2（LOG-029，不變）。**
  - 用 swe_early 做開關上限 B：高於中位數的回合改用 TR 的結果（`runs/eval/pilot/t3_tr_s0`），其餘保留本次 TT 的結果。
  - 預測：七類平均 ≥ 32.4 + 2。也和 TR（33.3）比。
  - 同一次執行用 err_early 做的開關並列顯示。結果是樣本內的，會偏樂觀。
- A2 仍以 W1 為門檻（LOG-029）。

## 3. 官方 checkpoint 在 dev 清單上的表現（描述性）

- `HuggingFaceVLA/smolvla_libero` 用和每一次 dev 評估相同的計畫和設定評估（batch 8、n_action_steps 5、bf16）。它排在 d1_gate 那組工作之後，在第 3 批的 slot 1 之前。
- **事先定好的讀法：**
  - 若它和 T0 平均（29.8）相差 5 分以內，論文寫「我們的 T0 和官方 checkpoint 在 LIBERO-Plus 上同一水準」。
  - 若它高出 5 分以上，論文寫「我們的 T0 比官方 checkpoint 低多少」。所有比較仍然只在我們自己的模型之間進行。
  - 兩種情況都不改任何規則。

## 4. 三個 C 線新項目和通過門檻（現在登記，凍結後執行）

| 項目 | 執行 | 通過門檻 |
|---|---|---|
| RandConv seed 1 | `m_invarrc_t3tr_s1`（slot 1） | LOG-008 的第 2 層：兩個 seed 平均比 T0 平均 ≥ +3，且每個 seed ≥ +1。類別差異只作描述 |
| 兩種擾動一起訓練 | 抖動和 RandConv 放進同一個不變性損失，seed 0 | 比 T0 平均 ≥ +3，**而且**外觀類比起點（T3-TR s0）≥ +3 |
| 不變性強度 | `c5_dose`，seed 0 | 描述性：加分是否隨權重單調變化 |

第 3 批的 C 線 seed 0 方法（動作空間的不變性；依 LOG-050 和 LOG-052 的 L1 規則）在第 3 批另外登記細節。

## 5. SO-101 真機方向檢驗（現在登記；Stage 2）

- **設定。**
  - SO-101 手臂上一個抓取放置任務。
  - 約 50 條遙操作示範，確切數量在開始收集的那份 log 裡定。
  - 從同一個 SmolVLA base 微調：T0 和 m_invar；時間允許的話加上 T3-TT。
- **條件。** 原本的場景、換燈光、換背景，每種條件每個模型 25 回合。兩種改變的條件就是本研究的外觀類。
- **預測（只看方向、只作描述；不做顯著性檢定）：**
  - **(RR-a)** 換燈光和換背景合併（每個模型 50 回合）：success(m_invar) ≥ success(T0)。
  - **(RR-b)** 若有跑 T3-TT：同一個合併中 success(T3-TT) ≤ success(T0)。
- **時間。** 1 月底到 2027-02-10，和 ElevateHead 共用手臂和 GPU。訓練步數、成功判定和重置流程在收集第一條示範前登記。

## 6. 修正的成本（實測）

- **推論。** 結構上不變。不變性損失和第二個視角只存在於訓練；測試時的網路就是同一個 SmolVLA。
- **訓練。** 同一台筆電上，30,000 步的訓練時間（來自佇列 log）：

| 執行 | 訓練時間 |
|---|---|
| T0 s2 | 7.80 小時 |
| T3-TR s2 | 8.58 小時 |
| `m_invar_t3tr_s0` | 12.33 小時 |
| `m_invarrc_t3tr_s0` | 12.72 小時 |

- 所以 m_invar 的訓練時間比 T3-TR 多約 **44%**，比 T0 多約 58%。多出來的是第二個增強視角。
- 每項都只有一次、在不同日子跑的，所以數字是概略值。這填入草稿的「[+X%]」。

## 7. 紀錄

- **m_invarrc 的類別檢查**（2026-12-03 15:00；規則在檢查前定好）。
  - 語言類排第 2/17（23.3），不是第 1，所以條件不成立，視為雜訊。
  - T3-TR 自己兩個 seed 的語言類就差 15 分。
  - 描述性：三個不變性模型在語言類排第 2–4。
  - slot 1 不提前，在凍結後最先跑。
- GPU 電源問題和 70 分鐘的延誤、m_invar seed 1 的結果和標題、LOG-049 的更正，都記在 LOG-052。

## 8. 佇列

- `eval_official_smolvla_libero` 插在最後一個 d1_gate 工作之後。
- 下列工作排到佇列最後，維持 LOG-040 的順序（路線 B 檢查和分布內評估在前）：`eval_w1_t3tt_s0`、`w1_report`、`gate_n1`、`gate_sel`、`gate_report`。
- 第 3 批（2026-12-05 晚上）可能調整它們的位置；任何調整都會寫 log。
