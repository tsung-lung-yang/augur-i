# LOG-056：進度尺的有條件小測試；T2 的 gate 維持不變

> 中文版。英文版是 `log/en/056_progress_ruler_small_test.md`，在同一個 commit 提交；兩者不同時以英文版為準（`log/en/README.md`）。

- 日期：2026-12-04（UTC+8）
- 上一份：LOG-055（`prereg-v50`，commit faf50c1）
- 狀態聲明。提交本 log 時：
  - 已看過：LOG-055 列的全部。
  - 沒看過，因為還不存在：新回合確認、任何尺體檢的結果、進度基底。
  - 若 `runs/eval/la2/confirm/report.txt`、`runs/pg` 或 `runs/eval/rlog/report.txt` 已存在，commit 指令會拒絕執行。

## 1. 不論新回合確認結果如何，登記的 T2 gate 照跑

- 用 LOG-051 選出的尺（fs4_t2）的 oracle gate 在完整 dev 清單上跑，並報告結果（LOG-053）。
- 新回合確認是描述性的（LOG-051），它的結果不改變 gate 跑不跑，也不改變順序。
- 用其他尺的 gate 在第 3 批依尺的體檢登記，排在 T2 gate 之後，和它並列報告，並寫明試過幾把尺。

## 2. 進度尺的小測試（探索性，凍結後）

- **挑選：**T3-TT s0 用 `sk:4`，子空間換成 LOG-055 的進度基底。用和體檢相同的 44 列（每 10 列的第 2 列）。
- **對照：**體檢中 T3-TT 在同樣這些列上的那次執行。那次實際執行的候選是從同一個產生器的 4 個中隨機抽的，正是登記的隨機對照，所以不用另外跑對照。
- **條件：**只有體檢報告沒有把 pg 標成「not promising」時才跑（`la_guard.py --skip-if`）；2026-12-05 12:00 之後不會再啟動。
- **報告：**`scripts/pgtest_report.py` 列出兩者的成功率、差值和配對 bootstrap 90% 區間，只作描述。44 回合的區間約 ±11 分。
- **佇列：**排在 `rlog_report` 之後、`eval_official_smolvla_libero` 之前，約 1.2 小時。預計 2026-12-05 08:15 左右結束，在 07:30 凍結之後，以凍結後結果報告（LOG-049）。
