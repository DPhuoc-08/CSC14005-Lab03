"""Chia train thành 20% khởi tạo + 80% luồng (issue #3, L-I1 · Đạt)."""
from __future__ import annotations

from typing import Sequence

from lab03.contracts import Stream


def make_stream(dataset: str, ids: Sequence[str], labels: Sequence[int], *, seed: int,
                init_frac: float = 0.2, n_batches: int) -> Stream:
    """Khởi tạo phân tầng theo nhãn; phần còn lại xáo theo seed rồi chia n_batches lô.

    Cùng seed → cùng kết quả. Mọi chiến lược dùng chung luồng của cùng seed.
    `n_batches` lấy theo code gốc của paper (Phúc ghi trong issue #7).
    """
    raise NotImplementedError("L-I1 (#3)")
