"""Độ đo (issue #5, L-I3 · Hiệp): Macro F1, Acc/P/R, độ dao động, paired bootstrap.

Độ dao động = độ lệch chuẩn của mức thay đổi F1 giữa hai phiên bản liền nhau.
"""
from __future__ import annotations

import numpy as np


def oscillation(f1_by_version: np.ndarray) -> float:
    raise NotImplementedError("L-I3 (#5)")


def paired_bootstrap(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *,
                     n_boot: int = 1000, seed: int = 0) -> dict:
    """Trả hiệu số Macro F1 (a - b) và KTC 95%."""
    raise NotImplementedError("L-I3 (#5)")
