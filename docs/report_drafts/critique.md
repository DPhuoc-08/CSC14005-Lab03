# §V-E Critical analysis of the original paper (issue #12, L-P4)

Draft ready to paste into Prism. Paper = Nguyen et al. (2026), Neural Comput. Appl. 38:445; page numbers are PDF pages ("Page n of 34"). Paper numbers go to `reports/facts_manual.yaml` with their page. Our numbers come from `reports/facts.yaml` after the test unlock (#16) and are marked `[TODO ...]` until then (keys listed in the notes below). The evidence table of L-P5 (#29, Khang) goes right after this section and is not counted in the 500 words.

---

## V-E. Critical Analysis

**Results and strengths.** Offline, DistilBERT-CNN reaches 56.32 Macro F1 on Task 1 (Table 12, p. 18), close to ViSoBERT-LSTM (56.80). Online, its best row is S3 with one epoch at 52.62 (Table 16, p. 20), below its own offline 20% row (53.64). The strategies are simple, and the released code and per-version logs enabled most checks below; the 52.62 row has no released log.

**(a) Epoch choice.** Table 16 lists E = 1 and E = 5 for every strategy. Versions are picked on dev (D10), but the text highlights "52.62% with just one epoch of training under Strategy 3" (p. 19), comparing epoch settings on test scores. We choose E on dev.

**(b) One run, no interval.** Each cell is one unseeded run (D9) without an interval, yet the text concludes that online strategies "significantly enhance performance" (p. 20). The gap between S3 and S2 at E = 1 is 1.95 points (52.62 vs 50.67). Over our three seeds the standard deviation is `[TODO s3_e1 std]` (S3) and `[TODO s2_e1 std]` (S2); the paired bootstrap interval of S3 − S2 is `[TODO CI]`.

**(c) The offline 20% row.** Its accuracy, precision and recall (56.14 / 58.98 / 53.90, Table 16) are identical to the offline 100% row of Table 12 (p. 18), while F1 differs (53.64 vs 56.32) (D16). Models trained on 20% and 100% of the data are unlikely to match on three metrics, so one row is probably copied. Our version 0 scores `[TODO offline20]`.

**(d) Table 17.** Its DistilBERT-CNN rows for S1–S3 repeat the Task 1 rows of Table 16 exactly (p. 20). The released Task 2 logs give F1 27.92 / 28.41 (S1, E = 1 / 5), 28.54 / 26.52 (S2) and 37.57 / 30.68 (S3). None exceeds the Task 2 offline row (38.55), and each is scored on only the final shuffled batch of 14 test postings, because the loader uses `shuffle=True` and `predictions` is overwritten after every batch (`model_2n.py:378–396, 665–710`, D13). These logs cannot support the claim that online beats offline on Task 2 (pp. 19–20) for DistilBERT-CNN.

**(e) Input template.** The stream is formatted by `experiments/utils.py:31-87`, while the initial model was trained on `create_X` text (D11). This mismatch may depress all online rows; we have not isolated the effect, so it stays inconclusive. We use one template (K5).

**(f) Baseline.** Online strategies are compared only with offline training on 20% of the data (p. 19). We add offline 100% as an upper bound: `[TODO offline100]` against `[TODO best online]`, difference `[TODO CI]`.

**Oracle gap (our measurement).** We also compute the best test F1 over all versions minus the test F1 of the dev-selected served model: `[TODO oracle_gap]`. This is not reported in the paper; it measures what dev-based selection leaves unused, not an error of the paper.

**Open questions.** Which dev metric drives acceptance in S2 and S3? Would the Task 2 ranking survive evaluation on the full test set? How much of the offline gap comes from (e)?

---

## Ghi chú cho Phước (không dán vào Prism)

**Bằng chứng từng ý** (đã đối chiếu T3 24/11 trên `paper.pdf` và `work/upstream`):

| Ý | Bằng chứng | Đã kiểm |
|---|---|---|
| Kết quả | Bảng 12 tr.18: DistilBERT-CNN F1 56.32, ViSoBERT-LSTM 56.80; Bảng 16 tr.20: S3 E=1 52.62, Offline 53.64 | đọc PDF |
| (a) | tr.19: "achieving a high F1-score of 52.62% with just one epoch of training under Strategy 3"; D10, D15 | trích nguyên văn |
| (b) | tr.20: "online strategies, especially Strategy 3, significantly enhance performance"; D9; S3 E=1 52.62 và S2 E=1 50.67 (Bảng 16) | đọc PDF |
| (c) | Bảng 16 tr.20: 56.14 / 58.98 / 53.90 / 53.64; Bảng 12 tr.18: Acc 56.14, F1 56.32, Pre 58.98, Rec 53.90 (thứ tự cột Bảng 12 là Acc F1 Pre Rec); D16 | đọc PDF |
| (d) | Bảng 17 tr.20, dòng Offline DistilBERT-CNN Task 2 F1 38.55; log `system/experiments/results/1/strat{0,1,2}/task2_distil_cnn_20_80_{1,5}epoch_*_evaltest*.csv`; `model_2n.py:672-690`; audit A-04; D13 | log và audit |
| (e) | `experiments/utils.py:31-87`; D11. v1 là mô hình ban đầu chèn tay (README code gốc), không phải phiên bản online. Dòng v1 của log dev E=1 và E=5 cùng `_id` `66bb4683…`, cùng acc/pre/recall; F1 0.364 khớp `system/models/v1_dev/task_1_cnn_distil.json`, còn 0.245283 ở log E=1 trùng F1 v1 Task 2 (`task_2_cnn_distil.json`, 0.24528326850308274) | log, file v1 (T6 27/11, theo review của Khang ở #54) |
| (f) | tr.19: "the offline learning with 20% data results provides a baseline" | đọc PDF |

**Còn phải làm:**
- `[TODO ...]`: điền sau khi mở khóa test (#16, ≤ T4 09/12), lấy từ các khóa `virecax.s3_e1.test.macro_f1` (std), `virecax.s2_e1.test.macro_f1` (std), `virecax.s3_e1_vs_s2_e1.test.diff_macro_f1`, `virecax.offline20.test.macro_f1`, `virecax.oracle_gap` của từng cấu hình; tên khóa offline 100% và cấu hình online tốt nhất chốt sau khi có `runs/`.
- Thêm vào `reports/facts_manual.yaml` (kèm trang) mọi số paper ở trên: 56.32, 56.80, 52.62, 53.64, 50.67, 1.95, 56.14, 58.98, 53.90, 38.55, 27.92, 28.41, 28.54, 26.52, 37.57, 30.68, 14. Bỏ 0.364 và 0.245 khỏi danh sách: (e) không còn dùng hai số này. Làm sau khi #39 và #41 merge, vì cả hai PR cũng sửa file này.
- Ý (e): theo #12, người làm chọn để ở thân bài hay chuyển sang §V-F. Bản nháp để ở thân bài, có ghi "inconclusive".
- Đếm chữ: phần tiếng Anh (từ "Results and strengths" đến hết "Open questions") phải ≤ 500.
