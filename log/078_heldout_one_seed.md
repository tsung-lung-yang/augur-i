# LOG-078：m_invar 與 d1_gate 在 held-out 上只評估 seed 0；seed 1 延後；(HO-m)、(HO-d) 現在不判定

> 中文版。英文版是 `log/en/078_heldout_one_seed.md`，在同一個 commit 中提交。兩者不一致時，以英文版為準（`log/en/README.md`）。

- 日期：2026-12-11（UTC+8）。前一筆：LOG-077（`prereg-v73`）。作者 2026-12-11 決定，當時兩個方法都還沒有任何 held-out 結果（commit 指令會檢查）。
- **變更（修改 LOG-073 第 3 節與 LOG-077）：**現在只在 held-out 上評估 m_invar 與 d1_gate 的 seed 0。seed 1 現在不跑；`ho_peek` 取消。理由：讓版本循環（LOG-076）約提早半天開始，GPU 留給循環。
- **影響：**(HO-m)、(HO-d) 需要兩個種子，**現在不判定**。seed 0 的結果只作為描述性、單一種子的結果，只用於診斷（DX-1 至 DX-4 用現有的種子計算）。它們不支持任何主張：如 LOG-073 所示，單一種子可能誤導。
- **之後：**如果 m_invar 或 d1_gate（或建立在它上面的版本）在停止時被選為候選，就在新確認清單上用三個種子確認（LOG-076 第 4 節）。更多種子的 held-out 評估留給 Charter。
- 不變：其他一切。
