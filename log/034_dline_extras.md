# LOG-034：TT 不變性實驗的有條件 seed 1、它的想像偏移，以及不變性訓練在分布內的代價

> 中文版。英文版為 `log/en/034_dline_extras.md`，同一個 commit 提交；兩者不一致時以英文版為準（`log/en/README.md`）。

- 日期：2026-11-30（UTC+8）
- 前一份：LOG-033（`prereg-v28`，commit 67ed5df）
- 狀態聲明。本紀錄 commit 時：
  - 已看過：`m_invar_t3tr_s0` 與 S4。
  - 還沒有結果：TT_OFF、S5、S4k、invarrc、T0-C、`m_invarrc_t3tt_s0`、分布內檢查、E1、slot 1、d1_gate。
  - 若 `eval_ttoff_t3_tt_s0` 的 done 檔已存在，commit 指令會拒絕執行。

---

## 1. 新增項目

| 工作 | 位置 | 內容 | 登記的預測 |
|---|---|---|---|
| `s5_m_invarrc_t3tt_s0`、`s5_report3` | 緊接在 `eval_m_invarrc_t3tt_s0` 之後 | 對 TT 不變性模型做 S5（LOG-032 第 3-1 節），約 5 分鐘 | **(S5-c)** 它的標準化 RandConv 偏移比 T3-TT s0 低 ≥ 30% |
| `ttinv1slot`（`scripts/dline_extra.py --ttinv1`） | 緊接在 `slot1` 之後、`dslot1` 之前 | `m_invarrc_t3tt` 的 seed 1，設定相同，只改成 `--seed=1`，約 17 小時 | 見 1-1 |
| `indist_m_invar_t3tr_s0`、`indist_m_invarrc_t3tr_s0`、`indist_invar_report` | `dslot2` 之後 | vanilla LIBERO goal + spatial、真實指令，和指令測試（LOG-009）相同的 100 個 episode，每個約 1 小時 | 見 1-2 |

### 1-1. `ttinv1slot`

- 只有在 `m_invarrc_t3tt_s0` 於相同 dev episode 上和 T3-TT s0 比，兩項 LOG-032 預測都成立（外觀類 ≥ +3、幾何類 ≥ −2），而且距離凍結至少還有 17 小時時才會跑；否則記錄 `not-run`。
- seed 1 的預測：
  - 外觀類 ≥ +3、幾何類 ≥ −2；
  - 比較對象：T3-TT s1 的 dev 結果若存在就用它，否則用 T3-TT s0。
- 若它有跑，`d1_gate` 很可能在凍結後才結束，屆時以凍結後的結果報告。

### 1-2. 分布內的代價

- `m_invar_t3tr_s0`、`m_invarrc_t3tr_s0` 各自 ≥ T3-TR s0 − 5 分（探索性，一個 seed）。
- 這些工作排在 d1_gate 之後。只有 `ttinv1slot` 和 `dslot2` 都沒有跑時，它們才會在凍結前結束。

## 2. 考慮過、但不在凍結前加入的項目

| 項目 | 原因 |
|---|---|
| 路線 B 的閉環方向檢查（LOG-027 第 5 節） | 擾動大小需要校準，而且要先有 S4k |
| 混合真實未來訓練的閉環測試 | 模型自己的想像只改善約 1%（O2），而且是在 T5 上 |
| 顏色版的 TT 不變性 | 顏色擾動幾乎無害（S2） |
| 路線 C 的 oracle 測試 | 需要存取和還原模擬器狀態，四天內風險太高 |

## 3. commit 前的檢查

全部使用合成的輸入：
- `dline_extra.py`（dry 模式）：
  - 兩項 seed 0 預測都成立時會執行；
  - 幾何類為 −3.3 時記錄 not-run；
  - 結果檔缺少時記錄 not-run；
  - 時間不夠時記錄 not-run。
- `indist_invar.py` 會報告差異和判定，缺少的模型會標示為 missing。
- `s5_shift.py` 的報告會印出 S5-c。

## 4. 不改變

- 先前所有的預測與規則。
- 不移除任何工作。
