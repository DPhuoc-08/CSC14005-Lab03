"""Claim C2 (issue #69, L-O5 · Hiệp): hàng đợi xếp theo rủi ro có tìm được tin bất thường sớm hơn thứ tự đến không.

Với mỗi k (phần trăm đầu hàng đợi), recall = số tin bất thường trong k% đầu / tổng số tin bất thường.
- Thứ tự theo rủi ro: sắp giảm dần theo điểm rủi ro, hòa thì giữ thứ tự đến (ổn định).
- Thứ tự đến: thứ tự dòng của file split (đây là proxy; dữ liệu không có dấu thời gian).
Điểm rủi ro: ViReCAX = P(WARNING) + P(SEEDING); EMSCAD = P(FAKE). Mọi hàm thuần numpy, không đọc file,
không đọc nhãn test (nhãn do `report.generate` truyền vào sau khi mở khóa).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Lớp bất thường theo dataset (chỉ số cột xác suất): ViReCAX CLEAN=0, WARNING=1, SEEDING=2; EMSCAD real=0, FAKE=1.
ABNORMAL_CLASSES = {"virecax": (1, 2), "emscad": (1,)}
DEFAULT_KS = (0.10, 0.20, 0.30)


def risk_score(probs: np.ndarray, dataset: str) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    return probs[:, list(ABNORMAL_CLASSES[dataset])].sum(axis=1)


def abnormal_mask(y: np.ndarray, dataset: str) -> np.ndarray:
    return np.isin(np.asarray(y), ABNORMAL_CLASSES[dataset])


def _top_n(n: int, k: float) -> int:
    if not 0 < k <= 1:
        raise ValueError(f"k must be in (0, 1], got {k}")
    return max(1, math.ceil(round(n * k, 9)))


def _recall_batched(abnormal: np.ndarray, order: np.ndarray, n_top: int) -> np.ndarray:
    """abnormal: (c, n) bool; order: (c, n) chỉ số xếp theo thứ tự đọc. Trả recall (c,), NaN nếu không có tin bất thường."""
    top = np.take_along_axis(abnormal, order[:, :n_top], axis=1).sum(axis=1)
    total = abnormal.sum(axis=1)
    return np.divide(top, total, out=np.full(len(total), np.nan), where=total > 0)


def recall_at_k(abnormal: np.ndarray, score: np.ndarray, k: float) -> float:
    """Recall bất thường trong k% đầu khi đọc theo điểm rủi ro giảm dần (hòa: giữ thứ tự đến)."""
    abnormal = np.asarray(abnormal, dtype=bool)
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    return float(_recall_batched(abnormal[None, :], order[None, :], _top_n(len(abnormal), k))[0])


def arrival_recall_at_k(abnormal: np.ndarray, k: float) -> float:
    """Recall bất thường trong k% đầu khi đọc theo thứ tự đến (thứ tự dòng)."""
    abnormal = np.asarray(abnormal, dtype=bool)
    order = np.arange(len(abnormal))
    return float(_recall_batched(abnormal[None, :], order[None, :], _top_n(len(abnormal), k))[0])


def triage_compare(abnormal: np.ndarray, scores: Sequence[np.ndarray], ks: Sequence[float] = DEFAULT_KS, *,
                   n_boot: int = 10_000, seed: int = 0, chunk: int = 500) -> dict:
    """So recall theo rủi ro với recall theo thứ tự đến, có KTC percentile 95% (paired bootstrap).

    scores: danh sách điểm rủi ro (n,) theo seed, cùng tập đánh giá. Mỗi lần lấy mẫu lại chỉ số tin (có hoàn lại)
    dùng chung cho thứ tự rủi ro (mọi seed) và thứ tự đến (sắp lại chỉ số mẫu tăng dần để giữ thứ tự đến).
    Trị thống kê là trung bình qua seed. `mean` là giá trị quan sát trên toàn bộ tập, không phải trung bình bootstrap.
    Trả {k: {risk, arrival, diff}} với mỗi mục {mean, ci_low, ci_high}, cùng `B`, `n`, `n_abnormal`.
    """
    abnormal = np.asarray(abnormal, dtype=bool)
    n = len(abnormal)
    if len(scores) == 0:
        raise ValueError("need at least one seed of scores")
    scores = [np.asarray(s, dtype=np.float64) for s in scores]
    if any(len(s) != n for s in scores):
        raise ValueError("scores and labels differ in length")
    if not abnormal.any():
        raise ValueError("no abnormal post in the evaluation set; recall is undefined")

    def stat(idx: np.ndarray) -> dict[float, tuple[np.ndarray, np.ndarray]]:
        ab = abnormal[idx]
        arrival_order = np.broadcast_to(np.arange(n), idx.shape)
        # idx đã sắp tăng dần theo từng hàng để "thứ tự đến" của mẫu bootstrap là thứ tự gốc
        out = {}
        risk_orders = [np.argsort(-s[idx], axis=1, kind="stable") for s in scores]
        for k in ks:
            n_top = _top_n(n, k)
            risk = np.mean([_recall_batched(ab, o, n_top) for o in risk_orders], axis=0)
            arrival = _recall_batched(ab, arrival_order, n_top)
            out[k] = (risk, arrival)
        return out

    observed = stat(np.arange(n)[None, :])
    rng = np.random.default_rng(seed)
    draws: dict[float, list] = {k: [] for k in ks}
    remaining = n_boot
    while remaining > 0:
        c = min(chunk, remaining)
        idx = np.sort(rng.integers(0, n, size=(c, n)), axis=1)
        for k, (risk, arrival) in stat(idx).items():
            draws[k].append((risk, arrival))
        remaining -= c

    def ci(values: np.ndarray) -> tuple[float, float]:
        lo, hi = np.nanpercentile(values, [2.5, 97.5])
        return float(lo), float(hi)

    result: dict = {"B": int(n_boot), "n": n, "n_abnormal": int(abnormal.sum()), "ks": list(ks)}
    for k in ks:
        risk_all = np.concatenate([d[0] for d in draws[k]])
        arrival_all = np.concatenate([d[1] for d in draws[k]])
        r0, a0 = float(observed[k][0][0]), float(observed[k][1][0])
        entry = {}
        for key, mean, dist in (("risk", r0, risk_all), ("arrival", a0, arrival_all), ("diff", r0 - a0, risk_all - arrival_all)):
            lo, hi = ci(dist)
            entry[key] = {"mean": mean, "ci_low": lo, "ci_high": hi}
        result[k] = entry
    return result
