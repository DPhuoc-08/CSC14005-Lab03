"""Cải tiến 2: trung bình trọng số EMA giữa các phiên bản (issue #15, L-X2 · Phước).

Thay bước kiểm tra trên dev của S2 (Polyak averaging; Izmailov et al. 2018). Đo thêm ECE.
Đăng ký bằng @register("ema").
"""
from lab03.strategies import register  # noqa: F401
