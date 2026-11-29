# QA của Lab 03: chấm sản phẩm trước khi nộp

> Từ T7 28/11/2026 nhóm làm **Option 1** (ứng dụng). R-SP dùng `final.yaml` **v2**. R-YT (`idea.yaml`) chỉ còn là lịch sử của hai đề xuất Option 2 đã rút lại (#13–#15, PR #70).

Bản gọn, học cách làm từ `ViJobGuard/qa/` nhưng không dùng chung code. Mục tiêu là **kết quả trung thực**: không báo "đạt" khi chưa kiểm, không làm nhẹ lỗi.

## 1. Luật

1. **Người viết không tự chấm.** Phiên hoặc người đã viết/sửa tài liệu không chấm tài liệu đó. Người chấm là subagent mới (không fork), chỉ nhận đường dẫn, dùng `qa/prompts/grade.md`.
2. Mỗi verdict có **trích dẫn nguyên văn** và vị trí. **UNVERIFIED không bao giờ tính là PASS.** Khi tóm tắt, FAIL/MISSING đứng đầu, dán nguyên văn từ file kết quả.
3. Không nói "đạt", "xong", "PASS" nếu không dẫn được file kết quả của lượt chấm trong cùng tin nhắn.
4. Chạy thử tiêu chí trên bản nháp để tìm chỗ mơ hồ: khi đó **sửa câu chữ của tiêu chí, không sửa kết quả**. Phước duyệt rồi đóng băng:
   `shasum -a 256 qa/criteria/idea.yaml qa/criteria/final.yaml > qa/criteria/SHA256SUMS` (v2 vẫn giữ `idea.yaml` trong file checksum để lịch sử không bị sửa).
   Trước mỗi lượt chấm: `shasum -a 256 -c qa/criteria/SHA256SUMS` phải sạch. Muốn đổi tiêu chí đã đóng băng: mở issue `change`, Phước duyệt, ra phiên bản mới.
5. Kết quả chấm lưu ở `Lab/Lab03/qa-private/` (ngoài repo, không commit): `qa-private/<đợt>-<YYYY-MM-DD>-<model>.json`.

## 2. Tiêu chí

| File | Chấm gì | Khi nào |
|---|---|---|
| `criteria/idea.yaml` (R-YT) | **Lịch sử, không chạy thêm.** Đã chấm `reports/proposals/withdrawn/{replay,ema}.md` ngày 26/11 | — |
| `criteria/final.yaml` (R-SP) v2 | Báo cáo PDF, repo, README, app, video, zip. 13 cổng cứng + 21 tiêu chí con có điểm (40/20/40); Option 1 không có bonus | Ba lượt theo lịch §3 |
| `criteria/plan.yaml` | Plan v3 và bản nháp issue (dùng một lần trong phiên lập plan, đường dẫn trỏ ra ngoài repo) | T4 18/11 |

Cách chia điểm con trong `final.yaml` là **diễn giải nội bộ**; đề chỉ có 3 dòng điểm (Lab03 l.192).

## 3. Lịch chấm

| Lượt | Ngày | Tài liệu | Tiêu chí | Ai chạy | Model người chấm | Điều kiện qua |
|---|---|---|---|---|---|---|
| Thử tiêu chí | T6 20/11 | bản nháp đề xuất mẫu + `drafts/` hiện có | idea, final | Phước | Sonnet | Phước duyệt câu chữ, đóng băng trước CN 22/11 |
| R-YT replay, R-YT EMA | T5 26/11 | đề xuất Option 2 | idea | Phước | Opus | Đã xong (10/10 mỗi ứng viên), nay là lịch sử |
| Thử tiêu chí v2 | T3 01/12 | `drafts/` mới nhất hoặc bản xuất từ Prism | final v2 | Phước | Sonnet | Phước duyệt câu chữ, đóng băng v2 trước R-SP #1 |
| R-SP #1 (số dev) | CN 06/12 | `drafts/2026-12-06.pdf` | final v2 | Phước | Sonnet | Không có gate FAIL ngoài G-01, G-04, G-05, G-06, G-11, G-13 (chưa áp dụng) |
| R-SP #2 (có số test) | T4 09/12 | `drafts/2026-12-09.pdf` | final v2 | Phước | Opus | Mọi gate trừ G-04, G-05, G-06 PASS (G-13 phải PASS) |
| R-SP #3 (cuối) | T5 10/12 tối | `drafts/2026-12-10.pdf` + zip + video | final v2 | Phước | model mạnh nhất có (Fable/Opus) | Mọi gate PASS |

"Ai chạy" là người khởi động lượt chấm. Người chấm luôn là subagent mới, nên người viết tài liệu vẫn được khởi động lượt chấm, miễn là không sửa kết quả.

Người chạy ghi vào issue L-Q1: ngày, model, đường dẫn file kết quả, số PASS/FAIL/UNVERIFIED.

## 4. Kiểm bằng script (đầu vào `MECH`)

| Lệnh | Việc | Kiểm |
|---|---|---|
| `python -m lab03.eval.check_numbers --pdf <pdf> --facts reports/facts.yaml` | L-I3 | G-08 |
| `python scripts/check_submission.py --zip <zip> --pdf <pdf> --video <file> --group-id <NN>` | L-R3 (Hiệp viết), L-R5 (Phước chạy) | G-03, G-04, G-05, G-06, G-09 |
| Mở link ở cửa sổ ẩn danh, ghi vào `qa-private/links-<ngày>.md` | Phước | G-01 |
| Kết quả chạy README trên máy sạch (comment của Khang ở #24), Phước chép vào MECH mục `readme_repro` và `app_smoke` | L-R3 | G-07, G-13 |

Hai script gộp output vào `qa-private/out/mech-<YYYY-MM-DD>.json`.

## 5. Đề xuất cho Phước (không làm tự động)

Hook `IntroML/.claude/hooks/qa_guard.py` hiện chỉ khóa `ViJobGuard/qa/criteria/`. Nếu muốn agent không ghi được vào `Lab/Lab03/CSC14005-Lab03/qa/criteria/` sau khi đóng băng, Phước tự thêm đường dẫn này vào hook.
