"""EMSCAD làm dataset mới (issue #4, L-I2 · Đạt).

Việc cần làm: tải, bỏ tin trùng hoàn toàn, chia 70/10/20 phân tầng (seed cố định),
lấy mẫu con train bằng cỡ train ViReCAX (giữ tỉ lệ nhãn), ghép trường, ghi đúng hợp đồng
như virecax.py. Ghi nguồn và giấy phép vào README.
"""
from pathlib import Path


def build(raw_path: Path) -> None:
    raise NotImplementedError("L-I2 (#4)")
