"""ViReCAX theo tiền xử lý của paper (issue #3, L-I1 · Đạt).

Việc cần làm:
- Đọc file gốc (train/dev/test của tác giả), giữ **bộ chia gốc** của paper.
- Tiền xử lý như paper: chữ thường, bỏ emoji và HTML, giữ ký tự đặc biệt ("20h/1 tuần").
- Ghép trường thành một chuỗi theo kiểu paper: "Tiêu đề: ... [SEP] ... [SEP] Tuổi tối đa: ...".
- Ghi data/virecax/{train,dev,test}.parquet theo `contracts.DATA_COLUMNS` / `TEST_COLUMNS`,
  nhãn test tách sang `test_labels.parquet`, tên nhãn vào `labels.json`.
"""
from pathlib import Path


def build(raw_dir: Path) -> None:
    raise NotImplementedError("L-I1 (#3)")
