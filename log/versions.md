# 版本表（從 LOG-081 開始）

> 中文版；英文版是 `log/en/versions.md`。兩者不一致時，以英文版為準。

- **範圍：** LOG-071 到 LOG-082 中有命名的版本。更早的探索項目沿用代號，這裡不編號；有遺漏的話，由之後的 LOG 更正。
- **編號：** 每條線依登記順序編號。
- **診斷：** 列出但不編號，不能算某條線的成功。

| 線 | 版本 | 代號 | 內容 | 狀態（2026-12-12） |
|---|---|---|---|---|
| gen | gen-v1 | m_invar_t3tr | 想像的外觀不變性（顏色擾動），TR | 開發 +2.7（4 種子）；held-out s0 +1.5；DX-3：開發加分集中在一半；不放大（LOG-081） |
| gen | gen-v2 | m_invarrc_t3tr | gen-v1 改用 RandConv 擾動 | s0 開發 36.7；s1 已排 |
| gen | gen-v3 | c_actinv_t3tr | gen-v1 ＋ 動作空間不變性 | C-2 −4.3；未晉級 |
| gen | gen-v4 | x80-ttt | m_invar s0 上的測試時自我調整（LOG-080） | 執行中 |
| gen | gen-v5 | gen5_fs03_t3tt | d1_gate 配方，預見權重 0.3（LOG-082）；(X81-NOFS) ≥ +2 才跑 seed 0 | 已排（有條件） |
| gen | 診斷 | gcon_nofs_t3tt | d1_gate 配方去掉預見損失（LOG-081） | 已排 |
| rep | rep-v1 | d1_gate_t3tt | 閘門想像 ＋ 條件 dropout 0.5，TT | 開發 +3.6、+3.1（2 種子）：候選；held-out s0 +3.9（已看過，不計入）；離線依賴比 0.999 |
| rep | rep-v2 | d1_gate_t5tt | rep-v1 配方套用到 T5 目標（LOG-081） | 已排 |
| rsn | rsn-v1 | b_prog（方向 B） | 用進度頭挑候選 | B 閘門 +1.0；未晉級 |
| rsn | rsn-v2 | D4 | 依想像誤差重新規劃 | 閘門 −2.1；未晉級 |
| rsn | rsn-v3 | D1 | 用結果訓練的挑選器，3 秒 | S6 3 秒 +2.5；未過閘門 |
| rsn | rsn-v4 | D2 | D1 的變體 | S6 +0.0；未晉級 |
| rsn | rsn-v5 | D1L | D1 看 5 秒（LOG-071） | 已排（先跑 5 秒上限量測） |
| rsn | rsn-v6 | x80-dr | d1_gate s0 上的偵測後重抽（LOG-080） | 執行中 |

**舊名 → 新名**（閱讀早期 LOG 時對照用）：

| 線 | 舊代號 | 新名 |
|---|---|---|
| gen | m_invar | gen-v1 |
| gen | m_invarrc | gen-v2 |
| gen | c_actinv | gen-v3 |
| gen | x80-ttt | gen-v4 |
| gen | gen5_fs03_t3tt | gen-v5 |
| rep | d1_gate | rep-v1 |
| rep | d1_gate_t5tt | rep-v2 |
| rsn | 方向 B | rsn-v1 |
| rsn | D4 | rsn-v2 |
| rsn | D1 | rsn-v3 |
| rsn | D2 | rsn-v4 |
| rsn | D1L | rsn-v5 |
| rsn | x80-dr | rsn-v6 |
