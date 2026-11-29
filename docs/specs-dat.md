# Spec công việc của Đạt · Lab 03 Option 1

**Phụ trách** · Đạt (`entidy06`) · **Cập nhật** · 29/11/2026
Theo dõi kết quả, người rà và điều kiện bàn giao tại issue tương ứng. Báo cáo dùng số dev cho bản 06/12 và số test sau lượt mở khóa đã duyệt cho bản 09/12.

| Việc | Tiến độ | Đầu ra và điều kiện hoàn thành | Người rà / mốc |
|---|---|---|---|
| [#9](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/9), [#63](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/63), [#23](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/23) | Nội dung và BibTeX đã viết | [§I-B, §II-A, §III-A, §IV-C, §V-B](report_drafts/dat_sections.md) và [§II-B](report_drafts/existing_solutions.md). Ghép bản Option 1 vào Prism, kiểm trích dẫn và bản biên dịch. §V-B nhận số từ #19. | Phước rà phần paper và Related Work. Phúc rà EMSCAD. Bàn giao nội dung 02/12, PDF nháp 06/12. |
| [#19](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/19) | Đã xác minh 7 cấu hình, 3 luồng và manifest. Chờ cache riêng và lượt chạy thật. | [PR #61](https://github.com/DPhuoc-08/CSC14005-Lab03/pull/61), 21 thư mục run và bảng EMSCAD gồm Macro F1, F1 lớp FAKE và PR-AUC. Bàn giao dev cho #23/#69. | Phúc. Cấu hình và lượt chạy theo mốc 01/12. Mở khóa EMSCAD tại GL3 theo #19. |
| [#21](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/21) | Phần data đã được đọc chéo. Phần đối chiếu log đã merge. | [Walkthrough](code_walkthrough.md) hiện có các module dữ liệu, tạo stream, manifest và script upstream. Dùng phần dữ liệu này để chuẩn bị đoạn quay. | Phúc, trước 06/12. |
| [#25](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/25) | Đã viết kịch bản Option 1. Chờ phần demo và số đo. | [Kịch bản](video_script.md), phần của Đạt 02:00–07:00. Thu đủ năm clip, dựng, đo thời lượng và lập bảng phút thực tế. | Phước. Clip 10/12 12:00, link cuối 11/12 12:00. |
| [#26](https://github.com/DPhuoc-08/CSC14005-Lab03/issues/26) | Đã diễn tập gói với PDF và video mẫu, qua 6/6 bước checker. | ZIP cuối không có `runs/`. Dùng PDF/video thật, Group-ID Moodle và `links.txt` chứa link, commit nộp cùng SHA-256 gói run riêng. Nộp Moodle và lưu biên nhận. | Phước. Group-ID trước GL4, nộp 11/12 trước 20:00. |

## EMSCAD · cấu hình chạy trong notebook CPU

Sau khi được duyệt, đặt `REF` của [notebook chung](../notebooks/run_cpu.ipynb) thành SHA chứa PR #61. Attach tập private `dphuoc08/lab03-data`. Kiểm hai tệp `emscad_distilbert.npy` và `emscad_distilbert.ids.json`, hash của cache và manifest hiện hành. Notebook chạy với ba split đặc trưng và nhãn train/dev. Tệp nhãn test để riêng ngoài notebook.

```python
configs = ["offline", "s1_e1", "s1_e5", "s2_e1", "s2_e5", "s3_e1", "s3_e5"]
RUNS = [(f"configs/emscad/{config}.yaml", seed) for config in configs for seed in (0, 1, 2)]
```

1. Tải `runs.zip` và kiểm đủ 21 cặp cấu hình/seed. Mỗi run có config, manifest hash, môi trường, `versions.csv` và xác suất dev/test. Offline có một phiên bản, online có v0 và 52 lần cập nhật.
2. Đăng commit đầu ra, bàn giao bảng dev cho #23. Chỉ chọn E* trên dev. Ghi split và nguồn trong chú thích §V-B.
3. Tại mốc #19, xác nhận bộ sinh bảng #53/#72 đã tích hợp và C1/C2 dev đủ đầu ra. Lượt mở khóa duy nhất đi qua lệnh chuẩn của #19 và lưu dòng `reports/test_unlock.log`. Thay số dev bằng số test đã kiểm nguồn cho bản báo cáo 09/12.

## Kiểm gói nộp

Tạo thư mục đóng gói từ tag đã chốt. Loại `code/runs/` khỏi bản xuất. Nhận link và SHA-256 gói run từ Phước để điền vào `links.txt`. Kiểm quyền riêng của các link chia sẻ dữ liệu với trợ giảng. Group-ID, PDF IEEE, video và link phải là bản nộp thật khi chạy checker lần cuối.

```bash
python code/scripts/check_submission.py --zip "[GroupNN].zip" \
  --pdf report.pdf --video demo.mp4 --group-id NN --out check.json
```

Chỉ ghi “đã nộp” khi Moodle có biên nhận. Kết quả diễn tập dùng mã nhóm và nội dung mẫu để xác nhận cách đóng gói.
