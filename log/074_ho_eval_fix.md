# LOG-074：在任何 held-out 評估開始前修正 `scripts/ho_eval.py`（LOG-073）

> 中文版。英文版是 `log/en/074_ho_eval_fix.md`，在同一個 commit 中提交。兩者不一致時，以英文版為準（`log/en/README.md`）。

- 日期：2026-12-11（UTC+8）。前一筆：LOG-073（`prereg-v69`）。
- `ho_eval.py` 依步數排序 checkpoint 資料夾，但訓練資料夾裡還有 `checkpoints/last`，會讓程式出錯停下。現在改用步數最大的那一個（沒有數字資料夾時才用 `last`）。當時還沒有任何 held-out 工作開始；其他都不變。
