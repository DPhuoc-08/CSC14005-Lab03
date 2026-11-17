"""S1, S2, S3 của paper (issue #7, L-M2 · Phúc).

- S1: đủ một lô → huấn luyện → thay mô hình ngay.
- S2: đủ một lô → huấn luyện → chỉ nhận nếu F1 trên dev tốt hơn phiên bản tốt nhất (dùng snapshot/restore).
- S3: như S1, cứ đủ M lô thì huấn luyện thêm một lần trên lô gộp (M × cỡ lô).
"""
from lab03.strategies import register  # noqa: F401
