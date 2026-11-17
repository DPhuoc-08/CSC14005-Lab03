"""Cải tiến 1: replay buffer (issue #14, L-X1 · Phúc).

Trộn mẫu cũ đã lưu vào mỗi lô (Chaudhry et al. 2019; Rolnick et al. 2019).
Đăng ký bằng @register("replay").
"""
from lab03.strategies import register  # noqa: F401
